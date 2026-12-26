"""Base adapter for processing SimulationExperiment metadata.

Extracts Python logic from Mako templates into reusable, testable methods.
Backend-specific adapters (NetworkDynamics, PyRates, etc.) inherit from BaseAdapter and override or extend as needed.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from tvbo.specify.elaboration.connections import dense_matrix
from tvbo.specify.elaboration.integration import (
    canonical_integration_method,
    declared_integration,
    is_fixed_step,
)
from tvbo.specify.elaboration.nodes import declared_node_count, dynamics_library, parse_node_parameters
from tvbo.specify.elaboration.noise import state_noise_sigmas
from tvbo.specify.elaboration.values import run_seed

if TYPE_CHECKING:
    from tvbo.run.analysis.bifurcation import BifurcationResult
    from tvbo.specify.datamodel import SimulationExperiment

from tvbo.specify.elaboration.connections import delay_declaration, network_couplings
from tvbo.specify.elaboration.coupling import sent_states, transmitted_states
from tvbo.specify.elaboration.distributions import (
    collect_param_distributions,
    collect_sv_distributions,
    get_distribution_seed,
    has_distributions,
)
from tvbo.specify.elaboration.nodes import node_dynamics_name
from tvbo.specify.elaboration.values import initial_value
from tvbo.specify.records import keyed_items


def require_observations(experiment, result, backend: str) -> None:
    """Raise where the experiment declares observations and *backend* returned a trajectory carrying no observation at all.

    The dispatcher's check on every backend's result, beside the one on what its record lists (`tvbo.specify.elaboration.refuse_unsupported`). It does not match names: a backend that emits observations under other names (brian2's `firing_rate_<pop>`) passes, and so does a result whose exploration carries observations, which a streamed grid reduces without a base trajectory's copy. A result without a trajectory (a continuation) is not checked.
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

    A backend states what makes it different — its `TEMPLATE`, and a `prepare_context` override where the shared context will not do — rather than restating how rendering works. `render_code` is inherited from here by every adapter that renders one template from one context.
    """

    TEMPLATE: str = ""
    """The Mako template this backend renders, relative to the template lookup root.

    Declaring it is what lets `render_code` be inherited. An adapter that renders more than one template — NeuroML picks between four by what the dynamics declares — states that choice in its own `render_code` instead.
    """

    REQUIRED_EDGE_ATTRIBUTES: tuple[str, ...] = ("weight",)
    """Edge attributes this backend cannot lower a multi-node network without, each on its own. A backend that reads a leadfield or a receptor type off the edges adds it here and `refuse_unrenderable` names it when a network lacks it."""

    DELAY_CARRIERS: tuple[str, ...] = ("length",)
    """Edge attributes this backend derives a delayed coupling's delays from, any one sufficing. Tract lengths over a conduction speed is what TVB and the CUDA kernel size their history buffer with; a backend that also takes explicit per-edge delays lists ``delay``."""

    def __init__(self, experiment: SimulationExperiment):
        self.experiment = experiment

    def render_code(self, **kwargs) -> str:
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
        """The context `render_code` renders: `prepare_context`, overridden per key by *kwargs*, once `refuse_unrenderable` has passed the declaration.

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
                "render_code where the backend chooses its template per experiment."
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
        """This backend's :func:`edge_needs` for this experiment: `REQUIRED_EDGE_ATTRIBUTES`, and `DELAY_CARRIERS` where a coupling is delayed."""
        network = getattr(self.experiment, "network", None)
        return edge_needs(network, self.REQUIRED_EDGE_ATTRIBUTES, self.DELAY_CARRIERS, self.delayed_couplings())

    def refuse_missing_edge_attributes(self) -> None:
        """This adapter's :func:`require_edge_attributes`: raise, by name, where the network lacks an edge attribute this backend reads."""
        require_edge_attributes(getattr(self.experiment, "network", None), self.backend, self.edge_needs())

    def refuse_unrenderable(self) -> None:
        """Raise where this backend's templates would drop part of the declaration and emit well-formed code for the rest.

        Here this is what the backend's record does not list (`tvbo.specify.elaboration.refuse_unsupported`), so an adapter called directly is held to it as one the registry calls, and `refuse_missing_edge_attributes`: a delayed coupling over a network with no tract lengths is the case every backend here would otherwise integrate instantaneous and report as a success. A backend overrides it, calling up, to name what else its templates do not lower and its record cannot say, because code that compiles and then answers a different question is indistinguishable from support to every caller that does not already know the answer.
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

    # ── Integration ──────────────────────────────────────────────────────

    def get_integration_info(self) -> dict:
        """The window a backend integrates, and which part of it is settling rather than measurement.

        ``duration`` is the MEASURED window and ``transient_time`` is prepended to it, so the total a backend integrates is ``transient_time + duration`` and raising the settle never silently shortens the data. Resolved once here, because the settle is a property of the experiment rather than of any one backend: every backend that needs it in steps wants the same ``round(transient_time / dt)``, and three copies of that arithmetic is how two of them came to disagree about what ``duration`` meant.

        ``method`` is returned under its canonical name (`canonical_integration_method`), whatever spelling the recipe wrote: ``euler``, ``rk4`` and ``RungeKutta4thOrder`` each reach a backend as the one name its solver table is keyed by, so no backend carries a spelling table of its own.

        A slot the recipe leaves out or writes ``None``, and every slot of an experiment without an integration, is the schema's default (`declared_integration`).

        Returns:
            ``dt``, ``duration`` (measured), ``method`` (canonicalised), ``transient_time`` in whole steps, so that the settle ends and the window opens on a step whatever was declared, ``total_duration`` (``transient_time + duration``, the window to integrate), and the same split in integration steps as ``n_transient`` and ``n_measured`` -- the first of which is the cut index between the two.
        """
        from tvbo.specify.elaboration.observation_sampling import tvb_iround

        integration = getattr(self.experiment, "integration", None)
        dt = float(declared_integration(integration, "step_size"))
        duration = float(declared_integration(integration, "duration"))
        n_transient = tvb_iround(float(declared_integration(integration, "transient_time")) / dt) if dt else 0
        transient = round(n_transient * dt, 12)  # rounded, so that 3 steps of 0.1 are 0.3
        return {
            "dt": dt,
            "duration": duration,
            "method": canonical_integration_method(declared_integration(integration, "method")),
            "transient_time": transient,
            "total_duration": transient + duration,
            "n_transient": n_transient,
            "n_measured": tvb_iround(duration / dt) if dt else 0,
        }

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
        integration_info = self.get_integration_info()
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


class ContinuationAdapter(BaseAdapter):
    """A backend that renders and runs one continuation at a time.

    The bifurcation backends do not render a whole experiment: they take a `(dynamics, continuation)` pair, once per continuation the experiment declares. This class resolves each pair, runs every one the experiment declares, and renders a pair through `TEMPLATE`, so a backend states only what it does with one resolved pair: `run_one`, and the context `_prepare_context` gives its template or a `render_continuation` of its own.
    """

    HOLDS_PARAMETERS = False
    """Whether the backend continues a system in which a continuation's ``held_parameters`` are unknowns held to their targets."""

    CONTINUES_FROM_CYCLES = False
    """Whether the backend runs the branches of a periodic-orbit branch (`cycle_branches`): its folds continued in two parameters, and its cycles continued in a second parameter."""

    BRANCH_COLUMNS = frozenset({"step", "param", "param2", "period", "stable", "specialpoint", "branch_id"})
    """What a result states of each step beside the states and the freed parameters."""

    RENDERS_A_CONTINUATION = True
    """Whether the backend's source is a continuation's workflow, which `render_code` refuses to render for an experiment that declares none; `False` where the source is the model alone."""

    def continuations(self) -> dict:
        """Every continuation the experiment declares; empty when it declares none."""
        return getattr(self.experiment, "continuations", None) or {}

    def resolve_continuation(self, continuation=None):
        """*continuation* if the caller named one, else the experiment's first.

        `None` when the experiment declares none, which the caller reports in its own terms — there is no useful default for "continue what?".
        """
        if continuation is not None:
            return continuation
        return next(iter(self.continuations().values()), None)

    def resolve_dynamics(self, continuation):
        """The `Dynamics` *continuation* runs on.

        A continuation may name its own, which is how a heterogeneous experiment picks one of the several its network holds; otherwise it runs on the experiment's. Naming one that resolves nowhere raises rather than silently falling back to the experiment's, since continuing a different model than the one asked for is the kind of wrong answer that looks like a right one.
        """
        experiment = self.experiment
        named = getattr(continuation, "dynamics", None)
        if named:
            name = str(named)
            if getattr(experiment.dynamics, "name", None) == name:
                return experiment.dynamics
            network_dynamics = getattr(experiment.network, "dynamics", None) if experiment.network else None
            if isinstance(network_dynamics, dict) and name in network_dynamics:
                return network_dynamics[name]
            raise ValueError(
                f"Continuation names dynamics {name!r}, which is neither the experiment's nor one of its network's."
            )
        if experiment.dynamics is not None:
            return experiment.dynamics
        raise ValueError(f"Cannot resolve dynamics for continuation {continuation!r}.")

    def prepare(self, model, continuation, name: str | None = None):
        """*model* as *continuation* starts on it, after `refuse_unrunnable` has checked the pair: `start_dynamics`.

        `run` and `render_code` hand every backend the model this returns, so a spec no backend runs is refused, by name, before anything is rendered or run, and every backend starts from the same parameter values.
        """
        self.refuse_unrunnable(model, continuation, name)
        return self.start_dynamics(model, continuation)

    @classmethod
    def refuse_unrunnable(cls, model, continuation, name: str | None = None) -> None:
        """Refuse a *continuation* of *model* that no continuation backend runs, or runs only by guessing what it asks for, naming it by *name*, else by its own.

        Raises:
            ValueError: If the continuation holds a parameter on a backend that holds none (`HOLDS_PARAMETERS`); if it, or the nested continuation of one of its branches, frees a parameter *model* does not declare; if it starts by an ``initial_state.method`` other than the `START_METHODS`, ``from_branch`` among them; if it frees no parameter, or more than one, since a two-parameter continuation is a branch of a one-parameter one (`is_codim2`); if a parameter it or a branch continues in has a bound neither it nor *model* declares (`parameter_bounds`); if a branch starts from no point a backend can read (`source_point`); if a branch and its nested continuation disagree on `bothside`; if a state or a freed parameter is named like a column of the result (`BRANCH_COLUMNS`); or if *model* has more than one mode, an axis no continuation backend lowers into the continued system.
        """
        from tvbo.specify.records import as_list

        modes = int(getattr(model, "number_of_modes", None) or 1)
        if modes > 1:
            raise ValueError(
                f"dynamics {getattr(model, 'name', '?')!r} has {modes} modes, and no continuation backend lowers the mode axis into the continued system; continue a single-mode model"
            )
        if continuation is None:
            return
        label = name or getattr(continuation, "name", None) or "?"
        freed = [str(p.name) for p in as_list(getattr(continuation, "free_parameters", None))]
        if taken := sorted(cls.BRANCH_COLUMNS & {*map(str, model.state_variables), *freed}):
            raise ValueError(
                f"continuation {label!r}: {taken} names a state or a freed parameter of {model.name!r} and a column of every continuation result; rename it in the model."
            )
        held = [str(h.parameter) for h in as_list(getattr(continuation, "held_parameters", None))]
        if held and not cls.HOLDS_PARAMETERS:
            raise ValueError(
                f"continuation {label!r} holds {', '.join(map(repr, held))} to a target, and {cls.__name__} continues no held parameter; continue it on bifurcationkit"
            )
        freed = as_list(getattr(continuation, "free_parameters", None))
        nested = [
            fp
            for branch in cls.declared_branches(continuation)
            for fp in as_list(getattr(getattr(branch, "continuation", None), "free_parameters", None))
        ]
        declared = list(getattr(model, "parameters", None) or {})
        unknown = list(dict.fromkeys(str(fp.name) for fp in (*freed, *nested) if str(fp.name) not in declared))
        if unknown:
            raise ValueError(
                f"continuation {label!r} frees {', '.join(map(repr, unknown))}, which the dynamics "
                f"{getattr(model, 'name', None)!r} does not declare; its parameters are {', '.join(declared) or 'none'}."
            )
        method = str(cls.initial_state(continuation).method)
        if method == "from_branch":
            raise ValueError(
                f"continuation {label!r} declares initial_state.method 'from_branch', which no continuation backend "
                "implements. A continuation from a special point of another is a branch of that continuation: declare it "
                "under its `branches`, with the `source_point` it starts from ('fold:1', 'hopf:all') and a nested "
                "`continuation` freeing the second parameter."
            )
        if method not in cls.START_METHODS:
            raise ValueError(
                f"continuation {label!r} declares initial_state.method {method!r}, which seeds a simulation, and a "
                f"continuation starts by one of {', '.join(cls.START_METHODS)}."
            )
        if not freed:
            raise ValueError(
                f"continuation {label!r} frees no parameter, and a continuation follows its solutions as one parameter "
                "varies: declare it in `free_parameters`, with the domain (lo, hi) it is continued within."
            )
        if len(freed) > 1:
            raise ValueError(
                f"continuation {label!r} frees {len(freed)} parameters ({', '.join(str(fp.name) for fp in freed)}), and a "
                "continuation frees one. A two-parameter continuation is a branch of it, started from one of its special "
                "points: declare the second parameter in the `free_parameters` of a branch's nested `continuation`, with "
                "the `source_point` it starts from."
            )
        cls.parameter_bounds(freed[0], model, f"continuation {label!r}")
        for branch_name, branch in cls.branches_of(continuation).items():
            try:
                cls.source_point(branch, continuation)
                cls.bothside(branch)
                second = cls.codim2_parameter(branch, continuation)
                if second is not None:
                    cls.parameter_bounds(second, model, f"branch {branch_name!r}")
                for below_name, below in cls.cycle_branches(branch, continuation).items():
                    cls.bothside(below)
                    cls.parameter_bounds(cls.codim2_parameter(below, continuation), model, f"branch {below_name!r}")
                    at = cls.source_value(below)
                    lo, hi = cls.parameter_bounds(freed[0], model, f"continuation {label!r}")
                    if at is not None and not lo <= at <= hi:
                        raise ValueError(
                            f"branch {below_name!r} starts at {freed[0].name} = {at:g}, outside the range from {lo:g} to {hi:g} its continuation covers."
                        )
            except ValueError as error:
                raise ValueError(f"continuation {label!r}: {error}") from error

    @staticmethod
    def branches_of(continuation) -> dict:
        """*continuation*'s branches keyed by name, however the declaration holds them; empty where it declares none."""
        branches = getattr(continuation, "branches", None) or {}
        if isinstance(branches, dict):
            return dict(branches)
        return {getattr(branch, "name", None) or f"branch_{i}": branch for i, branch in enumerate(branches)}

    @classmethod
    def declared_branches(cls, continuation) -> list:
        """Every branch *continuation* declares: its own, then those of its branches' nested continuations."""
        own = list(cls.branches_of(continuation).values())
        return own + [below for branch in own for below in cls.branches_of(getattr(branch, "continuation", None)).values()]

    @staticmethod
    def setting(slot: str, continuation, parent=None):
        """*slot* of *continuation*, or of *parent* where *continuation* leaves it unset: how a branch's nested continuation inherits every setting it leaves unset from its parent on every backend (`BranchSwitch.continuation`).

        ``None`` where neither declares it, so the caller names its backend's default for the run.
        """
        value = getattr(continuation, slot, None)
        return getattr(parent, slot, None) if value is None else value

    AUTO_CONSTANTS = {
        "NMX": ("max_steps", int, 1000),
        "DS": ("ds", float, 0.01),
        "DSMIN": ("ds_min", float, 1e-6),
        "DSMAX": ("ds_max", float, 0.1),
        "EPSL": ("newton_tol", float, 1e-7),
        "EPSU": ("newton_tol", float, 1e-7),
        "ITNW": ("newton_max_iterations", int, 5),
        "ITMX": ("newton_max_iterations", int, 9),
    }
    """The AUTO-07p constants a continuation declares, each with its slot, its type and its value where the slot is unset. AUTO tests the Newton correction rather than the residual, so ``newton_tol`` sets both of its relative criteria, EPSL on the parameter and EPSU on the state."""

    AUTO_FIXED_CONSTANTS = {"EPSS": 1e-6, "NWTN": 3, "IADS": 1, "IAD": 3, "ISP": 2, "MXBF": 50}
    """The AUTO-07p constants of every run on both AUTO backends: how precisely it locates a special point and how it adapts."""

    AUTO_LABELS = 9000
    """How many solutions a run saves at most. AUTO-07p writes a solution's number in four digits, and a run of more than 9999 cannot be read back."""

    @classmethod
    def auto_constants(cls, continuation, parent=None) -> dict:
        """The constants of a run of *continuation* on both AUTO backends: `AUTO_FIXED_CONSTANTS`, and those it declares (`AUTO_CONSTANTS`), each slot it leaves unset taken from *parent* (`setting`). A result is read from the solutions a run saves, so it saves every step, or every n-th where its steps are more than `AUTO_LABELS`."""
        constants = dict(cls.AUTO_FIXED_CONSTANTS)
        for key, (slot, cast, default) in cls.AUTO_CONSTANTS.items():
            value = cls.setting(slot, continuation, parent)
            constants[key] = cast(default if value is None else value)
        constants["NPR"] = 1 + constants["NMX"] // cls.AUTO_LABELS
        return constants

    @classmethod
    def auto_mesh(cls, branch, parent=None) -> dict:
        """The mesh AUTO-07p solves the cycles of *branch* on: the ``mesh_intervals`` and ``degree`` of its discretization, else of the one of *parent*, the branch of cycles it starts from, else of the schema's default one."""
        from tvbo.specify.datamodel import Discretization

        discretization = cls.setting("discretization", branch, parent) or Discretization()
        return {"NTST": cls.mesh_setting(discretization, "mesh_intervals"), "NCOL": cls.mesh_setting(discretization, "degree")}

    @staticmethod
    def mesh_setting(discretization, name: str) -> int:
        """The integer *name* (``mesh_intervals`` or ``degree``) of *discretization*: its parameter of that name where declared, the slot ``mesh_adaptation`` also uses, else its attribute, which carries the schema's default."""
        declared = getattr((discretization.parameters or {}).get(name), "value", None)
        return int(getattr(discretization, name) if declared is None else declared)

    @classmethod
    def auto_points(cls, run, kind: str, index: int | None = None) -> list[str]:
        """AUTO's labels, ``HB1`` the first, of the special points of the code *kind* on the branches of *run* that *index* selects (`select_points`)."""
        found = sum(len(branch.labels.by_label.get(kind) or {}) for branch in run)
        return cls.select_points([f"{kind}{ordinal}" for ordinal in range(1, found + 1)], index)

    @classmethod
    def free_parameter(cls, cont, model) -> tuple[str, float, float]:
        """The name of the primary free parameter of *cont* and its bounds, as `parameter_bounds` resolves them."""
        from tvbo.specify.records import as_list

        first = as_list(cont.free_parameters)[0]
        return (str(first.name), *cls.parameter_bounds(first, model, f"continuation {getattr(cont, 'name', None)!r}"))

    @staticmethod
    def parameter_bounds(free_parameter, model, owner: str) -> tuple[float, float]:
        """The ``(lo, hi)`` *free_parameter* is continued within, *owner* naming the continuation or branch that frees it, as ``"continuation 'eq'"``.

        Each bound is the free parameter's own domain's, else the domain of the parameter of that name *model* declares. There is no numeric default: the range decides which part of the diagram is computed, and no fixed interval fits parameters whose scales span orders of magnitude.

        Raises:
            ValueError: If neither declares a bound, naming the parameter and which bound is missing.
        """
        name = str(free_parameter.name)
        declared = getattr(free_parameter, "domain", None)
        parameters = getattr(model, "parameters", None) or {}
        own = getattr(parameters.get(name), "domain", None) if hasattr(parameters, "get") else None
        bounds = {}
        for side in ("lo", "hi"):
            value = getattr(declared, side, None)
            bounds[side] = getattr(own, side, None) if value is None else value
        missing = [side for side, value in bounds.items() if value is None]
        if missing:
            raise ValueError(
                f"{owner} continues {name!r} with no {' or '.join(missing)} bound: neither its domain nor the "
                f"dynamics' parameter {name!r} declares one. Declare the range it is continued within as its "
                f"`domain: {{lo: ..., hi: ...}}`."
            )
        return float(bounds["lo"]), float(bounds["hi"])

    @staticmethod
    def bothside(declaring) -> bool:
        """Whether *declaring*, a continuation or a branch of one, continues in both directions from where it starts.

        Its own ``bothside``, else, for a branch, its nested continuation's, else ``False``. A branch never takes its parent's, which is the direction of the parent's own start.

        Raises:
            ValueError: If a branch and its nested continuation both declare ``bothside`` and disagree.
        """
        own = getattr(declaring, "bothside", None)
        nested = getattr(getattr(declaring, "continuation", None), "bothside", None)
        if own is not None and nested is not None and bool(own) != bool(nested):
            raise ValueError(
                f"branch {getattr(declaring, 'name', '?')!r} declares bothside {bool(own)} and its continuation "
                f"bothside {bool(nested)}; declare it once, on the branch."
            )
        return bool(nested if own is None else own)

    START_METHODS = ("time_integration", "given", "newton")
    """The ``initial_state.method`` values every continuation backend starts by: integrating the model from its declared initial state (``time_integration``), starting at that state (``given``), or starting at the equilibrium Newton's method finds from it (``newton``, `newton_equilibrium`)."""

    @staticmethod
    def initial_state(continuation):
        """The `InitialState` *continuation* declares, else the schema's default one, which integrates for its default duration."""
        from tvbo.specify.datamodel import InitialState

        return getattr(continuation, "initial_state", None) or InitialState()

    @classmethod
    def integrates_to_start(cls, continuation) -> bool:
        """Whether *continuation* starts from the state its model reaches by time integration, rather than from the model's initial state as `start_dynamics` leaves it (``given``, ``newton``)."""
        return str(cls.initial_state(continuation).method) == "time_integration"

    @classmethod
    def start_dynamics(cls, model, continuation):
        """*model* as *continuation* starts on it: each parameter it frees set to the ``value`` it declares there, and, where it starts by ``newton``, each state variable's initial value set to the equilibrium `newton_equilibrium` finds; *model* itself where neither applies.

        The changes go to a copy, so every backend integrates to its starting equilibrium, or starts at it, from the same state and parameters, and the experiment's own dynamics is left as it was.

        Raises:
            ValueError: If *continuation* starts by ``given`` from a state that is not an equilibrium (`refuse_nonequilibrium`).
        """
        from tvbo.specify.records import as_list

        start = {
            str(fp.name): fp.value
            for fp in as_list(getattr(continuation, "free_parameters", None))
            if getattr(fp, "value", None) is not None
        }
        method = str(cls.initial_state(continuation).method)
        if start or method == "newton":
            model = model.copy()
        for name, value in start.items():
            model.parameters[name].value = value
        if method == "newton":
            equilibrium = cls.newton_equilibrium(model, continuation)
            for state, value in zip(model.state_variables.values(), equilibrium, strict=True):
                state.initial_value = value
        if method == "given":
            cls.refuse_nonequilibrium(model, continuation)
        return model

    @staticmethod
    def declared_state(model):
        """*model*'s declared initial state, each state variable's `tvbo.specify.elaboration.values.initial_value`, as every continuation backend reads it."""
        import numpy as np

        return np.array([initial_value(variable) for variable in model.state_variables.values()], dtype=float)

    @staticmethod
    def vector_field(model):
        """*model*'s right-hand side as a function of its state at time 0."""
        import numpy as np

        dfun = model.execute(format="python")
        return lambda u: np.asarray(dfun(u, 0.0), dtype=float)

    @classmethod
    def newton_equilibrium(cls, model, continuation) -> list[float]:
        """The equilibrium of *model* that Newton's method converges to from its declared initial state (`declared_state`), to a relative step of *continuation*'s ``initial_state.abs_tol``: SciPy's `root` by MINPACK's ``hybr``, a Newton iteration a trust region safeguards. On a network every node starts from it.

        Raises:
            RuntimeError: If the iteration does not converge, naming the model.
        """
        from scipy.optimize import root

        solution = root(
            cls.vector_field(model),
            cls.declared_state(model),
            method="hybr",
            tol=float(cls.initial_state(continuation).abs_tol),
        )
        if not solution.success:
            raise RuntimeError(
                f"initial_state.method 'newton' found no equilibrium of {getattr(model, 'name', '?')!r} from its initial state: {solution.message}"
            )
        return [float(value) for value in solution.x]

    @classmethod
    def refuse_nonequilibrium(cls, model, continuation) -> None:
        """Refuse a ``given`` start whose right-hand side exceeds *continuation*'s ``initial_state.abs_tol`` in any component.

        ``given`` declares the state an equilibrium. AUTO-07p takes it as the first point of the branch as it is, and BifurcationKit corrects it by Newton's method first, so a state that is not one would give the backends different branches.

        Raises:
            ValueError: If the declared initial state is not an equilibrium, naming the largest component of its right-hand side.
        """
        import numpy as np

        state = cls.declared_state(model)
        residual = float(np.max(np.abs(cls.vector_field(model)(state)))) if state.size else 0.0
        tolerance = float(cls.initial_state(continuation).abs_tol)
        if residual > tolerance:
            raise ValueError(
                f"continuation {getattr(continuation, 'name', None) or '?'!r} starts by initial_state.method 'given' from a state of "
                f"{getattr(model, 'name', '?')!r} that is not an equilibrium: its right-hand side reaches {residual:.3g}, above "
                f"abs_tol {tolerance:.3g}. Declare the equilibrium as the initial state, or start by 'newton', which finds the one near it."
            )

    @staticmethod
    def fortran_names(names, reserved=()) -> dict[str, str]:
        """Each of *names* as Fortran may declare it, keyed by the name: the one renaming both AUTO-07p Fortran emitters apply.

        Fortran is case-insensitive, so two names differing only in case are one symbol there. A name whose lowercase spelling is one of *reserved* (the enclosing subroutine's own arguments) is suffixed ``_par``; of names sharing a lowercase spelling, one starting in lowercase is suffixed ``low``, so ``A`` keeps its name and ``a`` becomes ``alow``. Every other name is its own.

        Raises:
            ValueError: If two of the Fortran names still differ only in case.
        """
        names = list(dict.fromkeys(str(name) for name in names))
        reserved = {str(name).lower() for name in reserved}
        lowered = [name.lower() for name in names]

        def rename(name):
            if name.lower() in reserved:
                return name + "_par"
            if name[0].islower() and lowered.count(name.lower()) > 1:
                return name + "low"
            return name

        renamed = {name: rename(name) for name in names}
        spelled: dict[str, list[str]] = {}
        for name, fortran in renamed.items():
            spelled.setdefault(fortran.lower(), []).append(name)
        clashes = [group for group in spelled.values() if len(group) > 1]
        if clashes:
            raise ValueError(
                "these names are one symbol in case-insensitive Fortran, and no rename separates them: "
                + "; ".join(", ".join(f"{name!r} as {renamed[name]!r}" for name in group) for group in clashes)
                + "."
            )
        return renamed

    SOURCE_KINDS = {"HB": "hopf", "LP": "fold", "BP": "bp"}
    """The special points a branch starts from, by canonical code (`tvbo.run.analysis.bifurcation.canonical_ty`), each with the name a result records its source by."""

    PERIODIC_ORBIT_SOURCE = "hopf:all"
    """Where a periodic-orbit branch declaring no `source_point` starts: every Hopf point, the one kind of point a periodic orbit is continued from, so the default decides nothing the branch kind has not."""

    @classmethod
    def source_point(cls, branch, parent) -> tuple[str, int | None]:
        """Where *branch* of the continuation *parent* starts, as ``(kind, index)``: `codim2_source` for a two-parameter branch (`is_codim2`), else ``("HB", periodic_orbit_source)``."""
        if cls.is_codim2(branch, parent):
            return cls.codim2_source(branch)
        return "HB", cls.periodic_orbit_source(branch)

    @classmethod
    def codim2_source(cls, branch) -> tuple[str, int | None]:
        """The special points a two-parameter *branch* continues, as `parse_source_point` reads its `source_point`.

        Raises:
            ValueError: If the branch declares none. Its kind decides what is computed, a fold curve from fold points or a Hopf curve from Hopf points, so there is no default to guess.
        """
        declared = getattr(branch, "source_point", None)
        if declared in (None, ""):
            raise ValueError(
                f"two-parameter branch {getattr(branch, 'name', '?')!r} declares no source_point, and its kind decides "
                "what is continued: from fold points a fold curve, from Hopf points a Hopf curve. Declare it, as "
                "'fold:<n>', 'hopf:<n>' or 'bp:<n>', or '<kind>:all' for every point of the kind."
            )
        return cls.parse_source_point(branch, declared)

    @classmethod
    def codim2_curve_name(cls, branch, point: str) -> str:
        """The name a codim-2 curve of *branch* is kept and stored under, *point* the special point it starts from as its kind's canonical code and 1-based ordinal (``LP2``).

        The branch's own name where its `source_point` selects one point, else that name suffixed ``_<point>``. A source point the backend cannot continue from is warned about and skipped, so a curve is told apart by this name, never by its position among the curves.
        """
        return str(branch.name) if cls.codim2_source(branch)[1] is not None else f"{branch.name}_{point}"

    @classmethod
    def parse_source_point(cls, branch, text) -> tuple[str, int | None]:
        """*text*, the `source_point` of *branch*, as ``(kind, index)``.

        The one reading of ``'<kind>:<index>'`` every continuation backend applies. ``kind`` is the canonical code of a `SOURCE_KINDS` special point, so ``hopf`` and ``HB`` name one kind. ``index`` is ``None`` for every point of that kind, written ``<kind>:all`` or a bare ``<kind>``, and otherwise the 1-based ordinal of one point, negative counting back from the last (`select_points`).

        Raises:
            ValueError: If the kind is none of `SOURCE_KINDS`, or the index is neither ``all`` nor a nonzero integer.
        """
        from tvbo.run.analysis.bifurcation import canonical_ty

        text = str(text)
        kind_text, _, index_text = text.partition(":")
        kind = canonical_ty(kind_text)
        index_text = index_text.strip()
        index = int(index_text) if re.fullmatch(r"[+-]?\d+", index_text) else None
        if kind not in cls.SOURCE_KINDS or index == 0 or (index is None and index_text.lower() not in ("", "all")):
            names = ", ".join(sorted(cls.SOURCE_KINDS.values()))
            raise ValueError(
                f"branch {getattr(branch, 'name', '?')!r} declares source_point {text!r}; the accepted forms are "
                f"'<kind>' or '<kind>:all' for every point of a kind, and '<kind>:<n>' for one, n = 1 the first and "
                f"n = -1 the last, with <kind> one of {names}."
            )
        return kind, index

    @classmethod
    def periodic_orbit_source(cls, branch) -> int | None:
        """The Hopf points a periodic-orbit *branch* starts from, as `parse_source_point`'s index: its `source_point`, else `PERIODIC_ORBIT_SOURCE`.

        A periodic orbit is continued from a Hopf point, so a periodic-orbit branch naming any other kind is refused rather than emitted as a Hopf switch that finds nothing and reports nothing.

        Raises:
            ValueError: If the branch starts from a special point other than a Hopf point.
        """
        declared = getattr(branch, "source_point", None)
        kind, index = cls.parse_source_point(branch, cls.PERIODIC_ORBIT_SOURCE if declared in (None, "") else declared)
        if kind != "HB":
            raise ValueError(
                f"periodic-orbit branch {getattr(branch, 'name', '?')!r} declares source_point {declared!r}, and a "
                "periodic orbit is continued from a Hopf point. No continuation backend emits equilibrium branch "
                "switching at a branch point or a fold; declare `hopf:<n>` or `hopf:all`, or continue the other "
                "equilibrium directly by starting at it (`initial_state: {method: given}`) or near it (`{method: newton}`)."
            )
        return index

    @classmethod
    def source_value(cls, branch) -> float | None:
        """The value of its parent's free parameter that *branch* starts from, where its `source_point` is ``at:<value>``; ``None`` for a branch that starts from special points.

        Raises:
            ValueError: If what follows ``at:`` is not a number.
        """
        kind, _, value = str(getattr(branch, "source_point", None) or "").partition(":")
        if kind.strip().lower() != "at":
            return None
        try:
            return float(value)
        except ValueError:
            raise ValueError(
                f"branch {getattr(branch, 'name', '?')!r} declares source_point {branch.source_point!r}; after 'at:' stands the value of the parent's free parameter the branch starts from, as 'at:0.15'."
            ) from None

    @classmethod
    def cycle_branches(cls, branch, parent) -> dict:
        """The branches of the periodic-orbit *branch* of the continuation *parent*, keyed by name: those its nested continuation declares.

        Each frees a second parameter in its own nested continuation, and its `source_point` says what it continues. From ``at:<value>`` it is the limit cycle found where *parent*'s free parameter takes that value, continued in the second parameter alone with the first held there (`source_value`). From the folds of the periodic-orbit branch (``fold:<n>``, ``fold:all``) it is the fold of limit cycles, continued in both parameters.

        Raises:
            ValueError: If *branch* is itself two-parameter, since no backend continues from a point of a two-parameter curve; if the backend runs no branch of a periodic-orbit branch (`CONTINUES_FROM_CYCLES`); if one of the branches frees no second parameter, starts from a special point other than a fold, or declares branches of its own.
        """
        below = cls.branches_of(getattr(branch, "continuation", None))
        if not below:
            return {}
        owner = f"branch {getattr(branch, 'name', '?')!r}"
        names = ", ".join(map(repr, below))
        if cls.is_codim2(branch, parent):
            raise ValueError(
                f"two-parameter {owner} declares the branches {names}, and no continuation backend continues from a point of a two-parameter curve."
            )
        if not cls.CONTINUES_FROM_CYCLES:
            raise ValueError(
                f"periodic-orbit {owner} declares the branches {names}, and {cls.__name__} runs no branch of a periodic-orbit branch; continue it on auto-07p."
            )
        for name, declared in below.items():
            if cls.codim2_parameter(declared, parent) is None:
                raise ValueError(
                    f"branch {name!r} of periodic-orbit {owner} frees no second parameter, and a branch of a periodic-orbit branch continues its cycles, or their folds, in one: free it in the `free_parameters` of the nested `continuation`."
                )
            if cls.source_value(declared) is None and cls.codim2_source(declared)[0] != "LP":
                raise ValueError(
                    f"branch {name!r} of periodic-orbit {owner} declares source_point {declared.source_point!r}, and a branch of a periodic-orbit branch starts from its folds ('fold:<n>', 'fold:all') or from the cycle at a value of the continuation's free parameter ('at:<value>')."
                )
            if cls.branches_of(declared.continuation):
                raise ValueError(
                    f"branch {name!r} of periodic-orbit {owner} declares branches of its own, which no continuation backend continues."
                )
        return below

    @classmethod
    def is_codim2(cls, branch, parent) -> bool:
        """Whether *branch* of the continuation *parent* is a two-parameter continuation, the one rule every continuation backend sorts its branches by.

        It is when the branch's nested continuation frees a parameter other than *parent*'s first free parameter, which the branch inherits as its primary; the first such parameter is the second (`codim2_parameter`). The nested ``free_parameters`` may therefore list the second parameter alone (``[C]``) or after the inherited primary (``[p, C]``). A branch whose nested continuation frees nothing, or only the primary, continues a periodic orbit in the primary alone.
        """
        return cls.codim2_parameter(branch, parent) is not None

    @staticmethod
    def codim2_parameter(branch, parent):
        """The `FreeParameter` a two-parameter *branch* of *parent* is continued in besides the primary it inherits, by `is_codim2`'s rule, or ``None`` for a one-parameter branch."""
        from tvbo.specify.records import as_list

        primary = next((str(fp.name) for fp in as_list(getattr(parent, "free_parameters", None))), None)
        nested = as_list(getattr(getattr(branch, "continuation", None), "free_parameters", None))
        return next((fp for fp in nested if str(fp.name) != primary), None)

    @staticmethod
    def select_points(points, index: int | None) -> list:
        """The entries of *points* a `source_point` index selects: all of them for ``None``, else the one at that 1-based ordinal, negative counting back from the last.

        A continuation that found no point of the kind selects none.

        Raises:
            ValueError: If *index* is past either end of a non-empty *points*.
        """
        points = list(points)
        if index is None or not points:
            return points
        position = index - 1 if index > 0 else len(points) + index
        if not 0 <= position < len(points):
            raise ValueError(
                f"source point {index} is out of range: the continuation found {len(points)} ({', '.join(map(str, points))})."
            )
        return [points[position]]

    def run(self, **kwargs) -> BifurcationResult | dict[str, BifurcationResult]:
        """Run every continuation the experiment declares, each through `run_one` on the dynamics `resolve_dynamics` finds for it, as `prepare` starts it.

        Every continuation is prepared before any is run, so a spec `refuse_unrunnable` refuses fails before the first continuation starts.

        Args:
            **kwargs: Forwarded to every `run_one`.

        Returns:
            The one result when the experiment declares one continuation, else every result keyed by continuation name.

        Raises:
            ValueError: If the experiment declares no continuation, or `refuse_unrunnable` refuses one.
        """
        continuations = self.continuations()
        if not continuations:
            raise ValueError(
                "No continuations defined. Add continuation specs via exp.continuations or load from a bifurcation YAML."
            )
        models = {name: self.prepare(self.resolve_dynamics(cont), cont, name) for name, cont in continuations.items()}
        results = {name: self.run_one(models[name], cont, name, **kwargs) for name, cont in continuations.items()}
        return next(iter(results.values())) if len(results) == 1 else results

    def run_one(self, model, continuation, name: str, **kwargs) -> BifurcationResult:
        """Run *continuation* on *model*, the pair `run` resolved and prepared; *name* is the key `run` files the result under."""
        raise NotImplementedError(f"{type(self).__name__} runs no continuation.")

    def render_code(self, model=None, continuation=None, **kwargs) -> str:
        """This backend's source for one continuation.

        *continuation* defaults to the experiment's first, and *model* to the dynamics `resolve_dynamics` finds for it — the dynamics `run` continues — and the pair is prepared as `run` prepares it (`prepare`), so the rendered source is the source that runs; *kwargs* is extra context for `render_continuation`. A backend whose source is a continuation's workflow (`RENDERS_A_CONTINUATION`) refuses an experiment that declares none.
        """
        continuation = self.resolve_continuation(continuation)
        if continuation is None and self.RENDERS_A_CONTINUATION:
            raise ValueError(
                "this backend renders the source of a continuation, and the experiment declares none. Add one under `continuations`."
            )
        model = self.prepare(model or self.resolve_dynamics(continuation), continuation)
        return self.render_continuation(model, continuation, **kwargs)

    def render_continuation(self, model, continuation, **kwargs) -> str:
        """The source for *continuation* on *model*, both already resolved and prepared: `TEMPLATE` rendered with `_prepare_context`."""
        return self.render_template(self._prepare_context(model, continuation, **kwargs))

    @staticmethod
    def _prepare_context(model, continuation, **kwargs) -> dict:
        """The template context for *continuation* on *model*: the pair, and *kwargs* as extra context."""
        return {"model": model, "continuation": continuation, **kwargs}
