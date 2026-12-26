"""Base adapter for processing SimulationExperiment metadata.

Extracts Python logic from Mako templates into reusable, testable methods.
Backend-specific adapters (NetworkDynamics, PyRates, etc.) inherit from BaseAdapter and override or extend as needed.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from tvbo.specify.elaboration.connections import delay_declaration, dense_matrix, edge_label, network_couplings
from tvbo.specify.elaboration.integration import integration_method, integration_window, is_fixed_step
from tvbo.specify.elaboration.nodes import declared_node_count, dynamics_library, parse_node_parameters
from tvbo.specify.elaboration.noise import state_noise_sigmas
from tvbo.specify.elaboration.values import run_seed

if TYPE_CHECKING:
    from tvbo.specify.datamodel import SimulationExperiment

from tvbo.specify.elaboration.coupling import coupling_evaluation_in_effect, sent_states, transmitted_states
from tvbo.specify.elaboration.distributions import (
    collect_param_distributions,
    collect_sv_distributions,
    get_distribution_seed,
    has_distributions,
)
from tvbo.specify.elaboration.nodes import node_dynamics_name
from tvbo.specify.records import keyed_items


def require_observations(experiment, result, backend: str) -> None:
    """Raise where the experiment declares observations and *backend* returned a trajectory carrying no observation at all.

    The dispatcher's check on every backend's result, beside the one on what its record lists (`tvbo.specify.elaboration.features.refuse_unsupported`). It does not match names: a backend that emits observations under other names (brian2's `firing_rate_<pop>`) passes, and so does a result whose exploration carries observations, which a streamed grid reduces without a base trajectory's copy. A result without a trajectory (a continuation) is not checked.
    """
    integration = getattr(result, "integration", None)
    explored = any(getattr(e, "observations", None) for e in (getattr(result, "explorations", None) or {}).values())
    if integration is None or getattr(integration, "observations", None) or explored:
        return
    if declared := [str(name) for name, _ in keyed_items(getattr(experiment, "observations", None), "observations")]:
        raise NotImplementedError(
            f"the {backend} backend returned the trajectory alone and none of the observations the experiment declares ({', '.join(declared)})."
        )


def edge_needs(
    network,
    required: tuple[str, ...] = ("weight",),
    delay_carriers: tuple[str, ...] = ("length",),
    delayed=None,
) -> list[tuple[str, tuple[str, ...]]]:
    """What a connectome backend reads off *network*'s edges, as ``[(what for, (attributes, any one of which supplies it)), ...]``.

    Each of *required* is needed on its own for any multi-node network — ``weight`` for the connectome. A delayed coupling needs one of *delay_carriers* besides, but only over a network that connects anything (`Network.has_connectome`): a node set has nothing to delay. *delayed* is the names of the delayed couplings, a bool, or ``None`` to read them off the network's own couplings. A network that generates its graph in the emitted code — a curated `graph_generator` ``type`` — needs nothing here; its matrices do not exist before the code runs.
    """
    if declared_node_count(network) <= 1 or getattr(getattr(network, "graph_generator", None), "type", None):
        return []
    needs = [("the connectome" if attr == "weight" else f"the {attr} it lowers", (attr,)) for attr in required]
    if delayed is None:
        delayed = [name for name, coupling in network_couplings(network).items() if getattr(coupling, "delayed", False)]
    if delayed and getattr(network, "has_connectome", True):
        names = ", ".join(delayed) if not isinstance(delayed, bool) else ""
        needs.append((f"the delayed coupling {names}".rstrip(), tuple(delay_carriers)))
    return needs


def require_edge_attributes(network, backend: str, needs) -> None:
    """Raise, naming what is missing, where *backend* would read an edge attribute *network* does not carry.

    *needs* is `edge_needs`'s list. Each is decided through `Network.carries`, from the header and the declaration, so nothing is read; an object without `carries` is left to the caller. Without this every backend here substitutes zeros or falls through to an instantaneous graph, and a run declared delayed integrates a different system and reports success.
    """
    carries = getattr(network, "carries", None)
    if not callable(carries):
        return
    for what_for, attributes in needs:
        if any(carries(a) for a in attributes):
            continue
        carried = ", ".join(getattr(network, "matrix_names", None) or []) or "no edge matrix"
        raise ValueError(
            f"the {backend} backend needs {' or '.join(attributes)} for {what_for}, and {network} carries {carried}. "
            "Add it to the network — a companion dataset edges/<name>, set_matrix(), or a per-edge parameter — or, for a delay, declare the coupling `delayed: false`."
        )


def refuse_declared_delays(network, backend: str, delayed=None) -> None:
    """Raise where *backend* would integrate a delayed coupling over a network that declares its delays (`Network.declares_delays`) and read none of the declaration.

    A backend that derives its delays from tract lengths in its own code, or reads them off the explicit edges, integrates those whatever the network's ``delay`` layer or the transforms on it say, and reports success. *delayed* is the names of the delayed couplings, a bool, or ``None`` to read them off the network's own couplings; with none delayed nothing reads a delay and nothing is refused. An object without `declares_delays` is left to the caller.
    """
    declared = delay_declaration(network)
    if declared is None:
        return
    if delayed is None:
        delayed = any(getattr(coupling, "delayed", False) for coupling in network_couplings(network).values())
    if not delayed:
        return
    raise NotImplementedError(
        f"the {backend} backend takes the delay of a delayed coupling from tract lengths or per-edge values in its own code, and {network} declares its delays itself, by {declared}, which that code would not read. "
        "Run it on tvboptim, pyrates or the python backend, which integrate the declared delays, or drop the declaration."
    )


class BaseAdapter:
    """Base class for backend adapters.

    Provides shared metadata processing that all code-generation backends need: dynamics library, node-dynamics mapping, coupling resolution, graph info, initial state parsing, etc.

    A backend states what makes it different — its `TEMPLATE`, and a `prepare_context` override where the shared context will not do — rather than restating how rendering works. `render` is inherited from here by every adapter that renders one template from one context.
    """

    TEMPLATE: str = ""
    """The Mako template this backend renders, relative to the template lookup root.

    Declaring it is what lets `render` be inherited. An adapter that renders more than one template — NeuroML picks between four by what the dynamics declares — states that choice in its own `render` instead.
    """

    REQUIRED_EDGE_ATTRIBUTES: tuple[str, ...] = ("weight",)
    """Edge attributes this backend cannot lower a multi-node network without, each on its own. A backend that reads a leadfield or a receptor type off the edges adds it here and `refuse_unrenderable` names it when a network lacks it."""

    DELAY_CARRIERS: tuple[str, ...] = ("length",)
    """Edge attributes this backend derives a delayed coupling's delays from, any one sufficing. Tract lengths over a conduction speed is what TVB and the CUDA kernel size their history buffer with; a backend that also takes explicit per-edge delays lists ``delay``."""

    def __init__(self, experiment: SimulationExperiment):
        self.experiment = experiment

    def render(self, **kwargs) -> str:
        """This experiment as backend source.

        Args:
            **kwargs: Extra context, overriding the prepared context per key.

        Returns:
            The rendered source, unformatted — normalising is the caller's step, and the backends whose output is not Python have nothing to normalise it with.

        Raises:
            NotImplementedError: If the adapter declares no `TEMPLATE`.
        """
        return self.render_template(self.render_context(**kwargs))

    def render_context(self, **kwargs) -> dict:
        """The context `render` renders: `prepare_context`, overridden per key by *kwargs*, once `refuse_unrenderable` has passed the declaration.

        A backend that runs the source it renders reads the result layout off this same context rather than preparing a second one.
        """
        self.refuse_unrenderable()
        context = self.prepare_context()
        context.update(kwargs)
        return context

    def render_template(self, context: dict) -> str:
        """`TEMPLATE` rendered with *context*.

        Raises:
            NotImplementedError: If the adapter declares no `TEMPLATE`.
        """
        from tvbo.generate import templates

        if not self.TEMPLATE:
            raise NotImplementedError(
                f"{type(self).__name__} declares no TEMPLATE. Set one, or override "
                "render where the backend chooses its template per experiment."
            )
        return templates.lookup.get_template(self.TEMPLATE).render(**context)

    # ── Dynamics library ─────────────────────────────────────────────────

    def build_dynamics_dict(self) -> OrderedDict:
        """Every distinct Dynamics of the experiment by name (`dynamics_library`)."""
        return dynamics_library(self.experiment)

    # ── Node-dynamics mapping ────────────────────────────────────────────

    def build_node_dynamics_map(self) -> dict[int, str]:
        """Map each node id to its dynamics name.

        Nodes without an explicit dynamics assignment use the default model.
        Returns {node_id: dynamics_name}.
        """
        exp = self.experiment
        model = exp.dynamics
        default_name = model.name if model else None
        nodes = getattr(exp.network, "nodes", None) or []
        return {node.id: node_dynamics_name(node, default_name) for node in nodes}

    def is_heterogeneous(
        self,
        dynamics_dict: OrderedDict | None = None,
        node_dynamics_map: dict | None = None,
    ) -> bool:
        """Check if the network has heterogeneous vertex types."""
        if dynamics_dict is None:
            dynamics_dict = self.build_dynamics_dict()
        if node_dynamics_map is None:
            node_dynamics_map = self.build_node_dynamics_map()
        if len(dynamics_dict) <= 1:
            return False
        default_name = next(iter(dynamics_dict.keys()))
        return any(v != default_name for v in node_dynamics_map.values())

    # ── Coupling ─────────────────────────────────────────────────────────

    def resolve_couplings(self) -> OrderedDict:
        """The network's couplings, keyed by the role each plays in it.

        A coupling that gathers nothing (`tvbo.specify.elaboration.coupling.gathers_nothing`) is left out: it sums nothing, so a backend emits no code for it and the inputs it would feed read zero. The one place a backend asks what couplings an experiment has, so that a template never derives it: a template that reads the model itself is a second answer to a question this class already answers, and the two drift. A backend needing them keyed differently overrides this and calls up — see ``TvboptimAdapter``. Each coupling carries its post-expression, the default one where it declares none (`Coupling.fill_post_expression`), also when it was put on the network after the experiment was built, and one with a parameter that neither its expressions nor the experiment's events read is refused (`Coupling.refuse_unread`).
        """
        from tvbo.specify.elaboration.coupling import gathers_nothing
        from tvbo.specify.methods.coupling import fill_network_couplings

        model = getattr(self.experiment, "dynamics", None)
        return OrderedDict(
            (key, coupling)
            for key, coupling in fill_network_couplings(self.experiment).items()
            if not gathers_nothing(model, coupling)
        )

    def get_default_coupling(self, all_couplings: OrderedDict | None = None):
        """The coupling a backend applies where an edge names none — the first declared."""
        if all_couplings is None:
            all_couplings = self.resolve_couplings()
        return next(iter(all_couplings.values()), None)

    def get_single_coupling(self, backend: str) -> dict:
        """The one coupling the model's coupling inputs read (`tvbo.specify.elaboration.coupling.wiring`), the default one where none reads any, under its key in the network, for *backend*, which computes a single coupling; empty for a network without one.

        Raises:
            NotImplementedError: The inputs read more than one coupling of the network.
        """
        from tvbo.specify.elaboration.coupling import wiring

        couplings = self.resolve_couplings()
        feeds = wiring(getattr(self.experiment, "dynamics", None), couplings)
        read = {feed.coupling: couplings[feed.coupling] for feed in feeds.values()}
        if len(read) > 1:
            fed = ", ".join(f"{name} reads {feed.coupling!r}" for name, feed in feeds.items())
            raise NotImplementedError(
                f"the {backend} backend computes one coupling per network, and the model's inputs read several: {fed}. Run the network on tvboptim or the python backend."
            )
        return read or dict(list(couplings.items())[:1])

    # ── Coupling dimension ───────────────────────────────────────────────

    @staticmethod
    def get_outdim(dynamics, coupling=None) -> int:
        """Coupling output dimension: the number of states *coupling* transmits (`sent_states`)."""
        if not dynamics or not dynamics.state_variables:
            return 1
        return len(sent_states(dynamics, coupling))

    @staticmethod
    def get_outsym_names(dynamics, outdim: int, coupling=None) -> list[str]:
        """Output symbol names for the edge model.

        Uses coupling.outsym if available, otherwise generates from coupling variables or state variables.
        """
        # Prefer coupling-defined outsym
        if coupling and getattr(coupling, "outsym", None):
            return list(coupling.outsym)
        if outdim == 1:
            return ["coupling"]
        cvars = transmitted_states(dynamics, coupling)
        if cvars:
            return [f"flow_{v}" for v in cvars]
        return [f"flow_{name}" for name in list(dynamics.state_variables.keys())[:outdim]]

    # ── Static / stochastic detection ────────────────────────────────────

    @staticmethod
    def is_static(dynamics) -> bool:
        """Check if dynamics is a static model (no differential equations)."""
        sys_type = getattr(dynamics, "system_type", None)
        if sys_type and "static" in str(sys_type).lower():
            return True
        return not dynamics.state_variables

    @staticmethod
    def is_stochastic_dynamics(dynamics_dict: OrderedDict) -> bool:
        """Detect a stochastic system: any state variable with a positive noise amplitude."""
        return any(max(state_noise_sigmas(dyn), default=0.0) > 0 for dyn in dynamics_dict.values())

    # ── Graph / network ──────────────────────────────────────────────────

    @property
    def backend(self) -> str:
        """This backend's name as an error message spells it and as its tool's record is found by: the adapter's class name without its suffix."""
        return type(self).__name__.removesuffix("Adapter")

    def delayed_couplings(self) -> list[str]:
        """The names of the couplings declared delayed, through `resolve_couplings` so a backend keying them differently is read the same way."""
        return [name for name, coupling in (self.resolve_couplings() or {}).items() if getattr(coupling, "delayed", False)]

    def edge_needs(self) -> list[tuple[str, tuple[str, ...]]]:
        """This backend's :func:`edge_needs` for this experiment, `REQUIRED_EDGE_ATTRIBUTES`, and `DELAY_CARRIERS` where a coupling is delayed, but for what an axis of one of its explorations writes, so the network needs hold no value of it."""
        network = getattr(self.experiment, "network", None)
        needs = edge_needs(network, self.REQUIRED_EDGE_ATTRIBUTES, self.DELAY_CARRIERS, self.delayed_couplings())
        sweeps = keyed_items(getattr(self.experiment, "explorations", None), "explorations")
        swept = {edge_label(str(axis)) for _, sweep in sweeps for axis, _ in keyed_items(sweep.space, "space")}
        return [(what_for, attributes) for what_for, attributes in needs if swept.isdisjoint(attributes)]

    def refuse_missing_edge_attributes(self) -> None:
        """This adapter's :func:`require_edge_attributes`: raise, by name, where the network lacks an edge attribute this backend reads."""
        require_edge_attributes(getattr(self.experiment, "network", None), self.backend, self.edge_needs())

    def refuse_unrenderable(self) -> None:
        """Raise where this backend's templates would drop part of the declaration and emit well-formed code for the rest.

        Here this is what the backend's record does not list (`tvbo.specify.elaboration.features.refuse_unsupported`), so an adapter called directly is held to it as one the registry calls, and `refuse_missing_edge_attributes`: a delayed coupling over a network with no tract lengths is the case every backend here would otherwise integrate instantaneous and report as a success. A backend overrides it, calling up, to name what else its templates do not lower and its record cannot say, because code that compiles and then answers a different question is indistinguishable from support to every caller that does not already know the answer.
        """
        from tvbo.specify.elaboration.features import refuse_unsupported

        refuse_unsupported(self.experiment, self.backend)
        self.refuse_missing_edge_attributes()

    def get_network_info(self) -> dict:
        """Extract network metadata: n_nodes, graph generator, edges, etc.

        ``has_graph_generator`` is the question a backend actually asks, resolved once here: does this generator name a curated ``type``, whose entry's ``bindings:`` block builds the graph? A generator declared by a Python ``builder:`` has already run and left its result in the weight and length matrices, so a backend that treats the bare presence of a generator as "build the graph from its entry" raises on it instead of integrating the matrices it was handed.
        """
        network = self.experiment.network
        n_nodes = getattr(network, "number_of_nodes", None) or getattr(
            network, "number_of_regions", 1
        )  # number_of_regions deprecated

        graph_gen = getattr(network, "graph_generator", None)
        nodes = getattr(network, "nodes", None) or []
        edges_list = getattr(network, "edges", None) or []

        return {
            "n_nodes": n_nodes,
            "nodes": nodes,
            "graph_gen": graph_gen,
            "has_graph_generator": bool(graph_gen and getattr(graph_gen, "type", None)),
            "has_explicit_edges": len(edges_list) > 0,
        }

    def listed_edges(self) -> list[tuple[int, int, object]]:
        """The network's explicit edges as ``(source row, target row, edge)``, in declaration order.

        Endpoints are resolved from `Node.id` through `Network.node_index_map`, the resolution `Network.matrix` applies, so a template that lists edges one by one addresses the same rows as the matrix it would otherwise emit. An edge without both endpoints is a template edge naming a companion matrix, not a connection, and is left out.
        """
        network = getattr(self.experiment, "network", None)
        placed = [e for e in (getattr(network, "edges", None) or []) if e.source is not None and e.target is not None]
        index_map = network.node_index_map() if placed else {}
        return [(index_map.get(e.source, e.source), index_map.get(e.target, e.target), e) for e in placed]

    def build_weight_matrix(self, listed_edges, threshold: int = 50) -> np.ndarray | None:
        """The weight matrix a template emits as a literal, source-by-target: ``W[i, j]`` is the weight of the edge ``i → j``, the orientation ``SimpleWeightedDiGraph(W)`` reads.

        `Network.matrix` is the one reading of the connectome — endpoints through `Network.node_index_map`, weights through `edge_param`, declared transforms applied — and it is target-by-source, the coupling convention, so it is transposed once here. ``None`` where the network lists at most *threshold* explicit edges (`listed_edges`), which a template emits one by one, and where it carries no matrix with more than one entry. A network that carries its connectome as a matrix has no edge objects at all — every builder-generated one is like this — and without its matrix the templates find no weights, no edges and no nameable generator, and the last branch of each builds an unweighted complete graph: the run succeeds and integrates a different network.
        """
        if listed_edges and len(listed_edges) <= threshold:
            return None
        from tvbo.specify.sources.array_formats import sender_row

        W = dense_matrix(getattr(self.experiment, "network", None), "weight")
        return sender_row(W) if W is not None and W.size > 1 else None

    # ── Per-node parameter parsing ───────────────────────────────────────

    @staticmethod
    def collect_all_distributions(dynamics_dict: OrderedDict, default_seed: int = 0) -> dict:
        """Collect SV and parameter distributions from all dynamics, each dynamics' seed being its first own `seed`, else *default_seed* (the run's).

        Returns {dyn_name: {'sv': [...], 'param': [...], 'has': bool, 'seed': int}}
        """
        result = {}
        for dyn_name, dyn in dynamics_dict.items():
            result[dyn_name] = {
                "sv": collect_sv_distributions(dyn),
                "param": collect_param_distributions(dyn),
                "has": has_distributions(dyn),
                "seed": get_distribution_seed(dyn, default_seed),
            }
        return result

    # ── Noise ────────────────────────────────────────────────────────────

    def collect_events(self) -> list:
        """Collect all events from experiment, nodes, and edges.

        Returns a list of (event, source) tuples where source is one of: 'experiment', 'node:{id}', 'edge:{idx}'.
        """
        exp = self.experiment
        events = []

        # Experiment-level events
        for ev in (getattr(exp, "events", None) or {}).values():
            events.append((ev, "experiment"))

        # Node-level events
        for node in getattr(exp.network, "nodes", None) or []:
            for ev in (getattr(node, "events", None) or {}).values():
                events.append((ev, f"node:{node.id}"))

        # Edge-level events
        for i, edge in enumerate(getattr(exp.network, "edges", None) or []):
            for ev in (getattr(edge, "events", None) or {}).values():
                events.append((ev, f"edge:{i}"))

        return events

    # ── Coupling observables ─────────────────────────────────────────

    def get_coupling_observed(self, all_couplings) -> dict:
        """Extract observed (obsf/obssym) from coupling definitions.

        Returns {coupling_name: [DerivedVariable, ...]}.
        """
        result = {}
        for c_name, c in all_couplings.items():
            obs = getattr(c, "observed", None) or {}
            if obs:
                result[c_name] = list(obs.values()) if isinstance(obs, dict) else list(obs)
        return result

    # ── Execution config ─────────────────────────────────────────────

    def get_execution_info(self) -> dict:
        """Extract execution config: whether to search a fixed point, and the run's seed (`execution.random_seed`, 0 where none is declared)."""
        execution = getattr(self.experiment, "execution", None)
        return {
            "find_fixpoint": bool(getattr(execution, "find_fixpoint", False)),
            "random_seed": run_seed(self.experiment),
        }

    # ── Full context for templates ───────────────────────────────────────

    def prepare_context(self) -> dict:
        """Build the full pre-computed context dict for template rendering.

        This is the main entry point: templates receive this dict instead of doing metadata processing themselves.

        The shape below is the shared one, not a contract every adapter keeps: a backend whose template needs something else entirely overrides this — `Brian2Adapter` returns a spiking build description — so a caller wanting *this* shape must build the adapter it belongs to rather than a bare `BaseAdapter`.
        """
        from tvbo.generate.backends.julia.model import julia_solver

        exp = self.experiment
        model = exp.dynamics

        dynamics_dict = self.build_dynamics_dict()
        node_dynamics_map = self.build_node_dynamics_map()
        all_couplings = self.resolve_couplings()
        coupling = self.get_default_coupling(all_couplings)

        coupling_vars = transmitted_states(model, coupling)
        outdim = self.get_outdim(model, coupling)
        outsym_names = self.get_outsym_names(model, outdim, coupling)

        network_info = self.get_network_info()
        integration_info = integration_window(self.experiment)
        dt = integration_info["dt"]
        method = integration_info["method"]

        is_hetero = self.is_heterogeneous(dynamics_dict, node_dynamics_map)
        noise_sigmas = exp.noise_sigma_array.tolist()
        is_stoch = bool(exp.noise_driven) or self.is_stochastic_dynamics(dynamics_dict)

        listed_edges = self.listed_edges()
        W = self.build_weight_matrix(listed_edges)

        exec_info = self.get_execution_info()

        # Distribution info
        dist_info = self.collect_all_distributions(dynamics_dict, exec_info["random_seed"])
        needs_random = any(d["has"] for d in dist_info.values())
        dist_seed = next((d["seed"] for d in dist_info.values() if d["has"]), 0)

        # Events
        all_events = self.collect_events()
        has_events = len(all_events) > 0

        # Coupling observables
        coupling_observed = self.get_coupling_observed(all_couplings)

        # Auto-extract tstops from conditional derived-variable breakpoints
        tstops = set()
        for dyn in dynamics_dict.values():
            for dv in (dyn.derived_variables).values():
                for branch in getattr(dv.equation, "conditionals", None) or []:
                    cond = getattr(branch, "condition", "") or ""
                    # Extract numeric values from conditions like "t <= 14400"
                    for m in re.findall(r"[\d.]+", cond):
                        try:
                            val = float(m)
                            if val > 0:
                                tstops.add(val)
                        except ValueError:
                            pass
        tstops = sorted(tstops)

        return {
            # Core objects (still needed by sub-templates)
            "experiment": exp,
            "model": model,
            "network": exp.network,
            "integration": exp.integration,
            # Pre-computed metadata
            "dynamics_dict": dynamics_dict,
            "node_dynamics_map": node_dynamics_map,
            "all_couplings": all_couplings,
            "coupling": coupling,
            "coupling_vars": coupling_vars,
            "outdim": outdim,
            "outsym_names": outsym_names,
            # Network
            "n_nodes": network_info["n_nodes"],
            "nodes": network_info["nodes"],
            "graph_gen": network_info["graph_gen"],
            "has_graph_generator": network_info["has_graph_generator"],
            "listed_edges": listed_edges,
            "has_explicit_edges": network_info["has_explicit_edges"],
            # State
            "sv_names": list(model.state_variables.keys()),
            "n_sv": len(model.state_variables),
            "is_heterogeneous": is_hetero,
            "is_stochastic": is_stoch,
            "noise_sigmas": noise_sigmas,
            # Integration
            "dt": dt,
            "duration": integration_info["duration"],
            "transient_time": integration_info["transient_time"],
            "total_duration": integration_info["total_duration"],
            "n_transient": integration_info["n_transient"],
            "n_measured": integration_info["n_measured"],
            "solver_method": julia_solver(method),
            # The step keywords of a DifferentialEquations.jl `solve` call: a fixed-step method is handed the declared step and told not to adapt it.
            "solve_kwargs": f"dt={dt}, adaptive=false, saveat={dt}" if is_fixed_step(method) else f"saveat={dt}",
            "needs_stiff": "auto" in method.lower(),
            # Graph
            "weight_matrix": W,
            # Distributions
            "dist_info": dist_info,
            "needs_random": needs_random,
            "dist_seed": dist_seed,
            # Events
            "all_events": all_events,
            "has_events": has_events,
            # Coupling observables
            "coupling_observed": coupling_observed,
            # Discontinuity times (from conditional derived variables)
            "tstops": tstops,
            # Execution
            "find_fixpoint": exec_info["find_fixpoint"],
            # Utilities (pass functions for template use)
            "is_static": self.is_static,
            "parse_node_parameters": parse_node_parameters,
        }


class StepAdapter(BaseAdapter):
    """A backend whose program writes the integration step out itself and computes one coupling per network."""

    def prepare_context(self) -> dict:
        """The model, its one coupling and the window the program integrates, of which a leading part settles and is not measured.

        Raises:
            ValueError: The integration method has no symbolic update expression, so there is no step to write.
        """
        experiment = self.experiment
        integration = getattr(experiment, "integration", None)
        if integration is not None and getattr(integration, "update_expression", None) is None:
            canonical = integration_method(integration.method, strict=False)
            raise ValueError(
                f"integration method {integration.method!r} ({canonical or 'a spelling tvbo does not know'}) has no "
                "symbolic update expression, and this backend renders the update step. Declare a fixed-step method, or "
                "run it on a backend that supplies its own solver."
            )
        couplings = self.get_single_coupling(self.backend.lower())
        return {
            "experiment": experiment,
            "model": experiment.dynamics,
            "couplings": couplings,
            "coupling": next(iter(couplings.values()), None),
            "settle": integration_window(experiment),
        }

    def coupling_evaluation(self) -> str | None:
        """The declared ``coupling_evaluation`` where it changes the system integrated (`coupling_evaluation_in_effect`), else ``None``."""
        experiment = self.experiment
        return coupling_evaluation_in_effect(experiment.integration, declared_node_count(experiment.network))
