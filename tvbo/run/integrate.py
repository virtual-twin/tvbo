"""tvbo's own integrator: a model alone (`integrate`) or a network of coupled models (`GraphRunner`), stepped in NumPy from the model's own equations.

It is the reference the tools are compared with, and the engine of the ``python`` backend (`record`). Every node advances synchronously by the declared integration method (`tvbo.specify.elaboration.integration.integration_step`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import networkx as nx
import numpy as np

from tvbo.specify.elaboration.integration import integration_step, integration_window


def record(experiment) -> dict:
    """What tvbo's own integrator records of *experiment*: the model alone where the experiment has one node, a `GraphRunner` where it declares a network, both stepped on the declared grid from the start of the settle."""
    from tvbo.generate.backends.base import BaseAdapter
    from tvbo.specify.elaboration.nodes import declared_node_count
    from tvbo.specify.elaboration.values import run_seed

    window = integration_window(experiment)
    settle, duration, dt = window["transient_time"], window["duration"], experiment.integration.step_size
    network = experiment.network
    # A single explicit node still declares a network; the count alone decides for every other form.
    if network is not None and (declared_node_count(network) > 1 or getattr(network, "nodes", None)):
        runner = GraphRunner(network, dt=dt, time_unit=experiment._clock())
        runner.add_local_model(experiment.dynamics)
        runner.add_couplings(BaseAdapter(experiment).resolve_couplings())
        return runner.run(settle + duration, integration=experiment.integration, seed=run_seed(experiment), start=-settle)
    opening = experiment.dynamics.get_initial_values(seed=run_seed(experiment))
    return integrate(experiment.dynamics, step_grid(settle, duration, dt), opening, experiment.integration)


def record_explorations(experiment, duration=None, dt=None) -> dict:
    """The declared explorations of *experiment* on tvbo's own integrator: each cell is `record` at that cell's values, for *duration* in steps of *dt* where they are given."""
    from itertools import product

    from tvbo.run.results.build import simulation_result
    from tvbo.run.results.types import ExplorationResult
    from tvbo.specify.elaboration.exploration import cell_values
    from tvbo.specify.pytree import Bunch
    from tvbo.specify.records import as_list, keyed_items

    results = {}
    for name, exploration in keyed_items(experiment.explorations, "explorations"):
        axes = as_list(getattr(exploration, "space", None))
        points = [cell_values(axis) for axis in axes]
        if empty := [str(axis.parameter) for axis, values in zip(axes, points, strict=True) if not values]:
            raise ValueError(
                f"exploration {name!r} states no points along {', '.join(empty)}: give `explored_values` or a `domain`."
            )
        observable = getattr(exploration, "observable", None)
        output = next(
            (str(value) for key in ("output", "function", "name") if (value := getattr(observable, key, None))), None
        )
        outputs = [output or next(iter(experiment.dynamics.state_variables))]
        cell = experiment.copy()
        cell.integration.duration = duration or cell.integration.duration
        cell.integration.step_size = dt or cell.integration.step_size
        parameters = cell.dynamics.parameters or {}
        names = [str(axis.parameter).split(".")[-1] for axis in axes]
        if foreign := [str(axis.parameter) for axis, key in zip(axes, names, strict=True) if key not in parameters]:
            raise NotImplementedError(
                f"tvbo's own integrator sweeps the parameters of the model, and exploration {name!r} varies {', '.join(foreign)}. Run it on tvboptim."
            )
        swept = [parameters[key] for key in names]
        courses = []
        for values in product(*points):
            for parameter, value in zip(swept, values, strict=True):
                parameter.value = float(value)
            courses.append(simulation_result(record(cell), cell).data.sel(variable=outputs))
        results[str(name)] = ExplorationResult(
            name=str(name),
            axes=[
                Bunch(name=str(axis.parameter), explored_values=np.asarray(values), n=len(values))
                for axis, values in zip(axes, points, strict=True)
            ],
            results=np.stack(courses),
            observable=", ".join(outputs),
            dt=cell.integration.step_size,
            output_names=outputs,
            dims=courses[0].dims,
            nodes=courses[0].indexes.get("node"),
        )
    return results


def step_grid(settle: float, duration: float, dt: float) -> np.ndarray:
    """The times a run records, *dt* apart from ``-settle`` to *duration*, both ends included, so the settle ends at 0 and the window after it holds the ``duration / dt`` samples every other tool records."""
    from tvbo.specify.elaboration.observation_sampling import tvb_iround

    return dt * np.arange(-tvb_iround(settle / dt), tvb_iround(duration / dt) + 1)


def integrate(model, t, u_0=None, integration=None, **drive) -> dict:
    """The recording of *model* by itself over the evenly spaced times *t*, from the state *u_0*, else its declared opening, at the first of them.

    A model in continuous time steps by the method *integration* declares, the schema's default where none is given, and one in discrete time (``system_type: discrete``) is iterated once per time. *drive* are arguments of the model's derivative function, such as ``stimulus``.

    Raises:
        ValueError: *t* is not evenly spaced, or the method has no update expression to step by.
    """
    t = np.asarray(t, dtype=float)
    spacing = np.diff(t)
    if spacing.size and not np.allclose(spacing, spacing[0]):
        raise ValueError("a python run steps by a fixed-step method, so its `t` must be evenly spaced.")
    states = [np.asarray(model.get_initial_values() if u_0 is None else u_0, dtype=float).ravel()]
    if getattr(model, "system_type", "continuous") == "discrete":
        advance = _iterated_map(model)
        for _ in t[:-1]:
            states.append(advance(states[-1]))
    else:
        if getattr(model, "stimulus", None):
            drive.setdefault("stimulus", model.stimulus.execute("python"))
        derivative, step = model.execute("python"), integration_step(integration)
        for time in t[:-1]:
            states.append(step(lambda u, s: derivative(u, s, **drive), states[-1], time, spacing[0]))
    return {"time": t, "data": np.stack(states)[..., None, None]}


def _iterated_map(model) -> Callable:
    """The next state of the discrete-time *model* as a function of its state, its derived quantities and parameters written into its equations."""
    from sympy import Symbol, lambdify

    from tvbo.specify.equations.text import mathematical_values

    equations = model.get_equations(format="dict")
    derived = {eq.lhs: eq.rhs for kind in ("derived-variables", "derived-parameters") for eq in equations.get(kind) or []}
    parameters = mathematical_values({Symbol(p.name): p.value for p in model.parameters.values()})
    following = [equation.rhs for equation in model.get_equations(format="state-equations").values()]
    for _ in derived:
        following = [expression.subs(derived) for expression in following]
    advance = lambdify(
        [Symbol(name) for name in model.state_variables], [expression.subs(parameters) for expression in following]
    )
    return lambda state: np.asarray(advance(*state), dtype=float)


class GraphRunner:
    """A network of coupled local models, integrated on the `networkx` graph of its connectome.

    A node of the graph holds its model, its state, the parameters it declares for itself and its compiled coupling; an edge holds the weight and the delay. The graph lists the nodes in the connectome's declaration order, which is the order the per-node declarations and labels are read in, and the integrator reads one edge per node pair.

    Args:
        connectome: The network. Its `create_graph` supplies the graph, and its declared nodes the per-node states, parameters and labels.
        dt: The integration step.
        time_unit: The clock *dt* is in. A connectome that declares its delays builds its graph from both (`Network.integrated_delays`).

    Raises:
        ValueError: The connectome holds parallel edges, typed projections between one pair of nodes.
    """

    def __init__(self, connectome, dt, time_unit=None):
        self.connectome, self.dt, self.couplings = connectome, dt, {}
        graph = connectome.create_graph(dt=dt, time_unit=time_unit)
        if graph.is_multigraph():
            if any(key > 0 for _, _, key in graph.edges(keys=True)):
                raise ValueError("GraphRunner integrates one edge per node pair; collapse parallel edges before running.")
            graph = nx.DiGraph(graph) if graph.is_directed() else nx.Graph(graph)
        self.graph = graph

    def add_local_model(self, model):
        """Put *model* on every node."""
        for data in self.graph.nodes.values():
            data["model"] = model

    def add_couplings(self, couplings):
        """Attach the couplings the nodes' afferent inputs go through, keyed by the role each plays in the network.

        Args:
            couplings: `Coupling`s by role (`BaseAdapter.resolve_couplings`), which feed each node's coupling inputs as `tvbo.specify.elaboration.coupling.wiring` assigns them, a node without afferents included; an empty mapping leaves every node uncoupled.

        Raises:
            TypeError: An entry of *couplings* is not a `Coupling`.
        """
        from tvbo.specify.datamodel import Coupling

        wrong = {key: type(c).__name__ for key, c in couplings.items() if not isinstance(c, Coupling)}
        if wrong:
            raise TypeError(f"GraphRunner integrates Couplings, keyed by role, through the nodes' inputs, not {wrong}")
        self.couplings = dict(couplings)

    def _open(self, seed=0):
        """Initialize each node's state and dynamics parameters from what it declares for itself.

        A node's `"state"`, and the `"trace"` that starts with it and is also its delay history, holds its model's opening, the draw `get_initial_values` makes on *seed* for every node of the graph (each state variable's declared distribution, else its initial value), as tvb and jax open, with each state the node declares in its place (`node_initial_states`), and its `"parameters"` the model's parameters it sets (`node_parameter_arrays`), both read at the node's position in the graph, its declaration order.
        """
        from tvbo.specify.elaboration.nodes import node_initial_states, node_parameter_arrays

        declared = {}
        n_nodes = self.graph.number_of_nodes()
        for position, node in enumerate(self.graph.nodes):
            model = self.graph.nodes[node]["model"]
            if id(model) not in declared:
                opening = np.asarray(model.get_initial_values(N=n_nodes, seed=seed), dtype=float)
                states = np.broadcast_to(opening.reshape(len(opening), -1), (len(opening), n_nodes))
                declared[id(model)] = (
                    node_initial_states(self.connectome, model, states),
                    node_parameter_arrays(self.connectome, model),
                )
            states, parameters = declared[id(model)]
            self.graph.nodes[node]["state"] = states[:, position]
            self.graph.nodes[node]["trace"] = [states[:, position]]
            self.graph.nodes[node]["parameters"] = {name: float(values[position]) for name, values in parameters.items()}

    def run(self, duration, integration=None, seed=0, start=0.0) -> dict:
        """The recording of the network over ``round(duration / dt)`` steps from the time *start*, below 0 for a settle before the measured window, each recorded state ``dt`` after the one before it, the first ``dt`` after *start*.

        The update is synchronous: every node's afferent input is computed from the states at the start of the step before any node advances. The input is read by every stage of the step, which is ``coupling_evaluation: per_step``; ``per_stage`` is refused wherever it would integrate another system (`coupling_evaluation_in_effect`).

        Args:
            duration: Simulated time, in the unit of ``dt``.
            integration: The experiment's `Integrator`; ``None`` integrates by the schema's default method.
            seed: The run's seed (`run_seed`), from which a declared initial-state distribution draws the opening.
            start: The time the run opens at.
        """
        from tvbo.specify.elaboration.coupling import coupling_evaluation_in_effect

        nodes, dt = self.graph.nodes, self.dt
        if coupling_evaluation_in_effect(integration, len(nodes)) == "per_stage":
            raise NotImplementedError(
                "integration.coupling_evaluation: per_stage re-evaluates the coupling at every stage of the step, and the Python graph runner "
                "computes each node's input once per step and holds it across the stages. Run the network on tvboptim, jax or networkdynamics, "
                "which honour per_stage, or declare per_step."
            )
        self._open(seed)
        models = {id(data["model"]): data["model"] for data in nodes.values()}
        derivatives = {key: model.execute("python-network") for key, model in models.items()}
        couplings = {key: node_coupling(model, self.couplings) for key, model in models.items()}
        for data in nodes.values():
            data["coupling"] = couplings[id(data["model"])]
        step, n_steps = integration_step(integration), int(round(duration / dt))
        for k in range(n_steps):
            afferent = {node: afferent_input(node, self.graph, dt) for node in nodes}
            for node, data in nodes.items():
                derivative, drive = derivatives[id(data["model"])], {"coupling": afferent[node], **data["parameters"]}
                data["state"] = step(lambda u, s, f=derivative, d=drive: f(u, s, **d), data["state"], start + k * dt, dt)
                data["trace"].append(data["state"])
        traces = np.stack([np.stack(data["trace"][1:]) for data in nodes.values()], axis=2)
        return {
            "time": start + dt * np.arange(1, n_steps + 1),
            "data": traces[..., None],
            "variables": list(next(iter(models.values())).state_variables),
            "nodes": getattr(self.connectome, "node_labels", None) or None,
        }


def afferent_input(node, G, dt):
    """Aggregate a node's afferent input at the start of the step its sources' traces end on, one value per global coupling input (`node_coupling`).

    Graph edges point in signal direction, so the afferents are the node's in-edges. Each coupling that feeds the node pre-transforms every afferent's source state against the node's own, the state one delay before the step where the coupling is delayed (`delayed_state`), weights and sums them, and post-transforms the sum, an empty one for a node without afferents; each input it feeds takes its row. An input no coupling feeds receives zero.
    """
    data = G.nodes[node]
    coupling = data["coupling"]
    signal = np.zeros(coupling.n_inputs)
    for transforms, fed in coupling.feeds:
        gx = transforms.zero
        for neighbor in G.predecessors(node):
            edge = G[neighbor][node]
            lag = edge["delay"] / dt if transforms.delayed else 0.0
            gx = gx + edge["weight"] * transforms.pre(delayed_state(G.nodes[neighbor]["trace"], lag), data["state"])
        rows = transforms.post(gx, data["state"])
        for index, row in fed:
            signal[index] = rows[row]
    return signal


def delayed_state(trace, lag):
    """The state *lag* steps before the last one in *trace*: linearly interpolated between recorded steps, and the first state where the lag reaches past it, the constant history every backend fills its delay buffer with."""
    position = len(trace) - 1 - lag
    if position <= 0:
        return trace[0]
    below = int(np.floor(position))
    fraction = position - below
    return trace[below] if fraction == 0 else (1 - fraction) * trace[below] + fraction * trace[below + 1]


class CouplingTransforms(NamedTuple):
    """A coupling compiled for one model: what `coupling_transforms` returns."""

    pre: Callable
    post: Callable
    zero: np.ndarray
    rows: int
    delayed: bool


def coupling_transforms(model, coupling) -> CouplingTransforms:
    """*coupling*'s pre- and post-transform on *model*, each name bound by the coupling contract (`bind`), the post-transform the default one where the coupling declares none (`Coupling.fill_post_expression`).

    ``pre(source, target)`` takes the two nodes' state vectors and reads the source's gathered states (the coupling's ``incoming_states``, else the model's coupling variables, in that order) as ``x_j``, the target's local states (its ``local_states``, else the gathered ones) as ``x_i``, a gathered source state by its bare name or as ``<state>_j``, and the target's own value of a state as ``<state>_i``. ``post(gx, target)`` reads the weighted sum ``gx``, its rows ``gx_<k>`` where ``pre`` is a list, ``x_i`` and ``<state>_i``. ``zero`` is an empty sum, shaped as ``pre``'s output, so a node without afferents receives the post-transform of zero, as on every array backend; ``rows`` is the number of rows the post-transform yields, and ``delayed`` whether the coupling reads its sources one delay back.
    """
    from sympy import Symbol, lambdify

    from tvbo.specify.elaboration.coupling import bind
    from tvbo.specify.elaboration.values import initial_value
    from tvbo.specify.equations.expression import parse_eq

    binding = bind(model, coupling.fill_post_expression())
    states = list(model.state_variables)
    gathered = [states.index(name) for name in binding.gathered]
    local = [states.index(name) for name in binding.x_i_states]
    bare = [states.index(name) for name in binding.bare]
    source_rows = [states.index(name) for name in binding.source]
    target_rows = [states.index(name) for name in binding.target]
    post_rows = [states.index(name) for name in binding.post_target]
    gx_rows = list(range(binding.components)) if binding.components > 1 else []
    parameters = dict(binding.parameters)

    def compile_(rhs, names):
        names = [*names, *parameters]
        return lambdify([Symbol(name) for name in names], parse_eq(rhs, parameters=names), "numpy")

    pre_fn = compile_(
        binding.pre,
        ["x_j", "x_i", *binding.bare, *(f"{s}_j" for s in binding.source), *(f"{s}_i" for s in binding.target)],
    )
    post_fn = compile_(
        binding.post,
        ["gx", *(f"gx_{k}" for k in gx_rows), "x_i", *(f"{s}_i" for s in binding.post_target)],
    )
    values = list(parameters.values())

    def pre(source, target):
        return np.asarray(
            pre_fn(source[gathered], target[local], *source[bare], *source[source_rows], *target[target_rows], *values),
            dtype=float,
        )

    def post(gx, target):
        gx = np.atleast_1d(gx)
        return np.atleast_1d(np.asarray(post_fn(gx, *gx[gx_rows], target[local], *target[post_rows], *values), dtype=float))

    probe = np.array([initial_value(sv) for sv in model.state_variables.values()])
    with np.errstate(all="ignore"):
        zero = np.zeros_like(pre(probe, probe))
        rows = post(zero, probe).size
    return CouplingTransforms(pre, post, zero, rows, binding.delayed)


class NodeCoupling(NamedTuple):
    """How a node of one model is coupled: its ``n_inputs`` global coupling inputs, in the order the ``python-network`` derivative function reads them (`get_coupling_terms`), and each coupling that feeds some of them, compiled (`coupling_transforms`), with the ``(input, row)`` pairs it feeds."""

    n_inputs: int
    feeds: tuple[tuple[CouplingTransforms, tuple[tuple[int, int], ...]], ...]


def node_coupling(model, couplings) -> NodeCoupling:
    """*model*'s global coupling inputs fed from *couplings*, keyed by the role each plays in the network, as `wiring` assigns them: each input the row of the coupling that feeds it.

    Raises:
        ValueError: A coupling's post-transform yields fewer rows than an input reads from it.
    """
    from tvbo.specify.elaboration.coupling import get_coupling_terms, wiring

    inputs = get_coupling_terms(model)[1]
    pairs: dict[str, list[tuple[int, int]]] = {}
    for name, feed in wiring(model, couplings).items():
        pairs.setdefault(feed.coupling, []).append((inputs.index(name), feed.index))
    feeds = []
    for key, fed in pairs.items():
        transforms = coupling_transforms(model, couplings[key])
        read = max(row for _, row in fed) + 1
        if transforms.rows < read:
            raise ValueError(
                f"{key}'s post-transform yields {transforms.rows} row(s), and {model.name} reads {read} from it into its coupling inputs {[inputs[i] for i, _ in fed]}"
            )
        feeds.append((transforms, tuple(fed)))
    return NodeCoupling(len(inputs), tuple(feeds))
