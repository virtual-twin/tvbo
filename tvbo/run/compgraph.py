"""Reference simulation of network dynamics on a computational graph.

Provides helpers that start each node's trace, compile each coupling with its states bound by name (`coupling_transforms`) and feed a model's inputs from them (`node_coupling`), propagate delayed coupling between nodes of a `networkx` graph, step every node synchronously by the declared integration method (`integration_step`), and collect the results into a [TimeSeries](../data/types.qmd).
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(x, **kwargs):
        """No-op ``tqdm`` fallback used when the package is unavailable."""
        return x  # No-op if tqdm not available


from tvbo.run.results.types import TimeSeries


def initialize_graph_states_with_history(G):
    """Start each node's trace, its states at t = 0, dt, 2 dt, …, at its initial state, keeping any state already set.

    A node that already carries a ``"state"`` (``GraphRunner.setup_initial_conditions`` puts the model's initial values there, with the states the node declares for itself) keeps it — overwriting with zeros would start every run from the origin whatever the model declares. The trace is also the delay history: a delayed read before t = 0 sees the initial state (`delayed_state`).
    """
    for node in G.nodes:
        state_dim = len(G.nodes[node]["model"].state_variables)
        state = G.nodes[node].get("state")
        state = np.zeros(state_dim) if state is None else np.asarray(state, dtype=float).ravel()
        G.nodes[node]["state"] = state
        G.nodes[node]["trace"] = [state]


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
    from tvbo.generate.printing.template_helpers import get_coupling_terms
    from tvbo.specify.elaboration.coupling import wiring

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


def compute_delayed_input_signal(node, G, dt):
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


def integration_step(integration):
    """One step of *integration*'s declared method, ``step(f, x, t, dt) -> x_next`` under the vector field ``f(x, t)``, each stage at its own time (`Integrator.stage_times`), evaluated from the method's intermediate and update expressions (`Integrator.enrich`), the scheme the code-generating backends render.

    An undeclared method is the schema's default (`BaseAdapter.declared_integration`). The noise and stimulus terms of a scheme are zero here: the Python backend integrates no noise, and a stimulus reaches a model through its derivative function. Both the graph runner and a single node's `Dynamics.run` step by it.

    Raises:
        ValueError: The method has no symbolic update expression, as an adaptive solver a backend supplies (Dopri5, VODE, Tsit5) has none.
    """
    from sympy import Symbol, lambdify

    from tvbo.generate.backends.base import BaseAdapter
    from tvbo.specify.datamodel import Integrator
    from tvbo.specify.equations.expression import parse_eq

    scheme = (
        integration if integration is not None else Integrator(method=BaseAdapter.declared_integration(None, "method"))
    ).enrich()
    update = getattr(getattr(scheme, "update_expression", None), "equation", None)
    if getattr(update, "rhs", None) is None:
        raise ValueError(
            f"the Python backend steps by the integration method's update expression, and {scheme.method!r} has none: it is an "
            "adaptive solver a backend supplies. Declare Euler, Heun or RungeKutta4thOrder, or run it on a backend that supplies the solver."
        )
    stages = list((scheme.intermediate_expressions or {}).items())
    zero = {Symbol("noise"): 0, Symbol("stimulus"): 0}
    head = [Symbol("X"), Symbol("dt")]
    derivatives = [Symbol("dX0")] + [Symbol(f"d{name}") for name, _ in stages]
    stage_fns = [
        lambdify(head + derivatives[: k + 1], parse_eq(stage.equation).subs(zero), "numpy")
        for k, (_, stage) in enumerate(stages)
    ]
    update_fn = lambdify(head + derivatives, parse_eq(update).subs(zero), "numpy")

    stage_times = list(scheme.stage_times().values())

    def field(f, x, t):
        return np.asarray(f(x, t), dtype=float)

    def step(f, x, t, dt):
        d = [field(f, x, t)]
        for stage_fn, after in zip(stage_fns, stage_times, strict=True):
            d.append(field(f, stage_fn(x, dt, *d), t + after * dt))
        return np.asarray(x + update_fn(x, dt, *d), dtype=float)

    return step


def update_node_state_with_delay(G, node, t, dt, input_signal, step):
    """Advance *node* by one *step* (`integration_step`) under its afferent *input_signal*, which every stage of the step reads, and the dynamics parameters it declares for itself (its ``"parameters"``)."""
    run_kwargs = {"coupling": input_signal, **G.nodes[node].get("parameters", {})}
    if G.nodes[node].get("stimfun", None) is not None:
        run_kwargs["stimulus"] = G.nodes[node]["stimfun"]
    dfun = G.nodes[node]["dfun"]
    new_state = np.asarray(step(lambda u, s: dfun(u, s, **run_kwargs), G.nodes[node]["state"], t, dt), dtype=float)
    G.nodes[node]["state"] = new_state
    G.nodes[node]["trace"].append(new_state)


def simulate_graph_dynamics_with_delay(G, T, dt, integration=None, start=0.0):
    """Integrate the graph for ``round(T / dt)`` steps of *integration*'s declared method (`integration_step`), from the time *start*, and return the time of each recorded state, ``dt`` to ``T`` after it: the clock tvboptim and TVB record on.

    The update is synchronous: every node's afferent input is computed from the states at the start of the step before any node advances, so no node reads a neighbour's state from within the step. The input is read by every stage of the step, which is ``coupling_evaluation: per_step``; ``per_stage`` is refused wherever it would integrate another system (`coupling_evaluation_in_effect`).
    """
    from tvbo.generate.backends.base import coupling_evaluation_in_effect

    if coupling_evaluation_in_effect(integration, G.number_of_nodes()) == "per_stage":
        raise NotImplementedError(
            "integration.coupling_evaluation: per_stage re-evaluates the coupling at every stage of the step, and the Python graph runner "
            "computes each node's input once per step and holds it across the stages. Run the network on tvboptim, jax or networkdynamics, "
            "which honour per_stage, or declare per_step."
        )
    step = integration_step(integration)
    n_steps = int(round(T / dt))

    for k in tqdm(range(n_steps)):
        inputs = {node: compute_delayed_input_signal(node, G, dt) for node in G.nodes}
        for node in G.nodes:
            update_node_state_with_delay(G, node, start + k * dt, dt, inputs[node], step)
    return start + dt * np.arange(1, n_steps + 1)


def collect_time_series(G, time_points, labels=None):
    """Gather per-node simulation traces into a single `TimeSeries`.

    Each node's trace after its initial state is expanded to 4D and concatenated along the node axis, then wrapped in a [TimeSeries](../data/types.qmd) labelled with the model's state-variable names and, where *labels* are given, the nodes' labels.

    Args:
        G: The graph whose nodes hold their simulated `"trace"` and model metadata.
        time_points: The time of each recorded state, shared by all nodes (`simulate_graph_dynamics_with_delay`).
        labels: One label per node, in the graph's node order, carried as the ``"Space"`` labels; ``None`` leaves the nodes unlabelled.

    Returns:
        A `TimeSeries` holding the stacked node traces with state-variable and node labels.
    """
    node_time_series = []

    for node in G.nodes:
        expanded_ts = expand_to_4d(np.stack(G.nodes[node]["trace"][1:]))
        node_time_series.append(expanded_ts)
    time_series_4d = np.concatenate(node_time_series, axis=2)

    dimensions = {"State Variable": list(G.nodes[node]["model"].state_variables.keys())}
    if labels:
        dimensions["Space"] = [str(label) for label in labels]
    return TimeSeries(time_points, time_series_4d, labels_dimensions=dimensions)


def expand_to_4d(array):
    """Expand dimensions of the input array to ensure it has 4 dimensions."""
    while array.ndim < 4:
        array = np.expand_dims(array, axis=-1)  # Add dimensions at the end
    return array
