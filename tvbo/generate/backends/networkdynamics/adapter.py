"""Writes a `SimulationExperiment` as a NetworkDynamics.jl script."""

from __future__ import annotations

import numpy as np

from tvbo.generate.backends.base import BaseAdapter
from tvbo.generate.backends.julia.model import initial_state_draws
from tvbo.specify.elaboration.coupling import is_list_expression, sent_states
from tvbo.specify.elaboration.generators.catalog import curated_binding
from tvbo.specify.elaboration.integration import declared_integration
from tvbo.specify.elaboration.nodes import parse_node_parameters
from tvbo.specify.elaboration.starts import StartKind, parameter_starts, refuse_second_definition, start_draw
from tvbo.specify.records import slot_of, value_of
from tvbo.specify.sources.array_formats import sender_row

LISTED_EDGE_LIMIT = 50
"""The most listed edges the template adds one by one; a network listing more is emitted as its weight matrix."""

COUPLING_STATE_SENTINELS = ("incoming_states", "local_states")
"""A pre-expression that is one of these names reads the declared state itself: tvboptim's identity pre-expression, the vectorised sum of the sources' values."""


def _graph_edges(i: int, j: int, edge) -> list[tuple[int, int]]:
    """The `SimpleDiGraph` edges a listed edge ``i → j`` adds: both directions of an undirected edge, as `Network.matrix` mirrors it."""
    if not edge.directed and i != j:
        return [(i, j), (j, i)]
    return [(i, j)]


def _rhs(equation) -> str | None:
    """*equation*'s right-hand side as text, or ``None`` where there is no equation."""
    rhs = getattr(equation, "rhs", None)
    return None if rhs is None else str(rhs).strip()


def _is_julia_body(text: str) -> bool:
    """Whether *text* is Julia statements written for the edge itself, several lines or an ``e_dst``/``obsout`` assignment, rather than one expression."""
    return "\n" in text.strip() or "e_dst[" in text or "obsout[" in text


def edge_expression(text: str, coupling, model, parameters: list[str]) -> tuple[str, bool]:
    """*text*, one of *coupling*'s expressions, as Julia over an edge's arguments, and whether it holds one value per vertex output.

    An edge reads the vertex outputs (`sent_states`): ``v_src`` of the source, ``v_dst`` of the target. The names resolve as `tvbo.specify.elaboration.coupling.bind` binds them for every backend: ``x_j[k]`` is the ``k``-th gathered state (0-based) at the source and ``x_i[k]`` the ``k``-th local state at the target, the gathered ones where the coupling declares no local states; ``<state>_j`` is a gathered state at the source, ``<state>_i`` a declared state at the target, and a gathered state's bare name its value at the source; the whole expression ``incoming_states`` or ``local_states`` is the one state the coupling declares, read at the source as tvboptim's identity pre-expression is. Unindexed ``x_j`` and ``x_i`` are the rows they stand for, so the expression is evaluated elementwise (``@.``) where one of them stands for several, and on the one row otherwise.

    Raises:
        NotImplementedError: A name that is neither one of *parameters* nor resolves as above, a state no vertex output carries, an index past the rows, an unindexed ``x_i`` over several local states other than the outputs, a list-valued expression, or an identity expression over several states. Each would emit Julia that fails or reads another state.
    """
    import sympy as sp

    from tvbo.generate.printing.array_names import ARRAY_FUNCTION_MAPPINGS
    from tvbo.generate.printing.code import render_expression
    from tvbo.specify.elaboration.coupling import bind
    from tvbo.specify.equations.expression import parse_eq

    name = coupling.name
    binding = bind(model, coupling)
    states = [s for s in model.state_variables if s not in parameters]
    outputs = sent_states(model, coupling)
    row = {s: k for k, s in enumerate(outputs, start=1)}
    rows = {"x_j": list(binding.gathered) or outputs, "x_i": list(binding.x_i_states) or outputs}

    def refuse(what: str):
        raise NotImplementedError(
            f"coupling {name}'s expression {text!r} {what}, and a NetworkDynamics.jl edge reads only the outputs of its two vertices, "
            f"the states {outputs} the coupling transmits. List the state in the coupling's `incoming_states` or mark it `coupling_variable: true`."
        )

    if is_list_expression(text):
        raise NotImplementedError(
            f"coupling {name}'s pre_expression {text!r} is a list of components, which the NetworkDynamics.jl templates do not lower: a vertex applies the post-expression to each summed component on its own. Run it on tvboptim."
        )
    if text in COUPLING_STATE_SENTINELS:
        if len(binding.states) != 1:
            raise NotImplementedError(
                f"coupling {name}'s pre_expression `{text}` is the identity over the states it declares, {list(binding.states)}, and the NetworkDynamics.jl templates lower it over exactly one."
            )
        text = binding.states[0]
    expr = parse_eq(
        text,
        parameters=[*parameters, "x_j", "x_i", *states, *(f"{s}_j" for s in states), *(f"{s}_i" for s in states)],
        functions=list(ARRAY_FUNCTION_MAPPINGS["julia"]),
    )

    def read(vertex: str, state: str) -> sp.Symbol:
        if state not in row:
            refuse(f"reads the state `{state}` at the {'source' if vertex == 'v_src' else 'target'}")
        return sp.Symbol(f"{vertex}[{row[state]}]")

    vertex_of = {"x_j": "v_src", "x_i": "v_dst"}
    indexed_reads = {}
    for indexed in expr.atoms(sp.Indexed):
        base = str(indexed.base.label)
        if base not in vertex_of:
            continue
        k = indexed.indices[0]
        if len(indexed.indices) != 1 or not k.is_Integer or not 0 <= int(k) < len(rows[base]):
            refuse(f"indexes {indexed}, past the {len(rows[base])} row(s) of `{base}`")
        indexed_reads[indexed] = read(vertex_of[base], rows[base][int(k)])
    expr = expr.xreplace(indexed_reads)
    free = {str(s) for s in expr.free_symbols} - {str(s) for s in indexed_reads.values()}
    unindexed = [x for x in vertex_of if x in free]
    elementwise = any(len(rows[x]) > 1 for x in unindexed)
    replace = {}
    for x in unindexed:
        if elementwise and rows[x] != outputs and len(rows[x]) > 1:
            raise NotImplementedError(
                f"coupling {name}'s expression {text!r} reads `{x}` unindexed, the states {rows[x]}, and a NetworkDynamics.jl edge evaluates it elementwise over the vertex outputs {outputs}. Index the states, as `{x}[k]`."
            )
        replace[sp.Symbol(x)] = sp.Symbol(vertex_of[x]) if elementwise and len(rows[x]) > 1 else read(vertex_of[x], rows[x][0])
    aliases = {f"{s}_j": ("v_src", s) for s in binding.gathered} | {f"{s}_i": ("v_dst", s) for s in binding.states}
    aliases |= {s: ("v_src", s) for s in binding.gathered if s not in binding.parameters}
    for alias, (vertex, state) in aliases.items():
        if alias in free and alias not in vertex_of:
            replace[sp.Symbol(alias)] = read(vertex, state)
    unresolved = sorted(free - set(parameters) - {str(s) for s in replace} - {"t"})
    if unresolved:
        raise NotImplementedError(
            f"coupling {name}'s expression {text!r} reads {', '.join(f'`{u}`' for u in unresolved)}, which is neither one of its parameters nor a state it declares in "
            "`incoming_states` or `local_states`, so no backend binds it. Declare the parameter, or the state the coupling reads."
        )
    julia = render_expression(expr.xreplace(replace), format="julia", parameters=parameters)
    return (f"@. {julia}" if elementwise else julia), elementwise


def node_expression(text: str, coupling, model) -> tuple[str, list[str]]:
    """*text*, *coupling*'s post-expression, with every state it reads at the target node (`CouplingBinding.x_i_states`) under one name, ``<state>_i``, and the states it reads.

    Raises:
        NotImplementedError: ``x_i`` unindexed over several states, which holds one value per state where a vertex sets one input.
    """
    import sympy as sp

    from tvbo.specify.elaboration.coupling import bind
    from tvbo.specify.equations.expression import parse_eq

    binding = bind(model, coupling)
    rows = binding.x_i_states
    names = [*binding.parameters, "gx", "x_i", *(f"{s}_i" for s in model.state_variables)]
    expr = parse_eq(text, parameters=names)
    indexed = {read: sp.Dummy(rows[int(read.indices[0])]) for read in expr.atoms(sp.Indexed) if str(read.base.label) == "x_i"}
    expr = expr.xreplace(indexed)
    if sp.Symbol("x_i") in expr.free_symbols and len(rows) != 1:
        raise NotImplementedError(
            f"coupling {coupling.name}'s post_expression {text!r} reads `x_i` unindexed, the states {list(rows)}, and a NetworkDynamics.jl vertex applies it to one input at a time. Index the states, as `x_i[k]`."
        )
    if rows:
        expr = expr.xreplace({sp.Symbol("x_i"): sp.Symbol(f"{rows[0]}_i")})
    expr = expr.xreplace({state: sp.Symbol(f"{state.name}_i") for state in indexed.values()})
    read = [s for s in model.state_variables if sp.Symbol(f"{s}_i") in expr.free_symbols]
    return (str(expr), read) if read else (text, [])


def coupling_split(coupling, model) -> dict:
    """What NetworkDynamics.jl evaluates for *coupling* on an edge between vertices of *model*, and what once per node, on the edges' sum.

    Every edge multiplies its pre-expression by the connection's weight, the connectome's entry the template sets on it, as every other backend multiplies ``pre(x_i, x_j)`` by ``W[i, j]``. The weight is an edge parameter of its own: ``w``, or ``weight`` where the coupling declares a ``w``, so a declared ``w`` keeps its declared value inside the pre-expression. A coupling declaring both is refused, and so is a pre-expression reading the weight's name without declaring it, which would weight the connection twice.

    A parameter lives where its expression is evaluated. ``edge_parameters`` are the ``(name, default)`` pairs the edge model carries: those the pre-expression or an edge observable reads and those only an edge event reads, which its callback addresses, then the weight. ``post_parameters`` are the ``(name, symbol, default)`` triples the vertex model carries for the post-expression, under ``<coupling>_<name>`` so they cannot collide with the node's own parameters; a parameter both expressions read is on both. ``post`` is the post-expression, or ``None`` where it is absent or the identity ``gx``, and ``post_function`` the Julia function the edge template defines for it.

    ``edge_body`` is the edge function's statements (`edge_expression`): the weighted pre-expression written into ``e_dst``, or a Julia body written for the edge, followed by the weighting. ``outdim`` is the number of values the edge sends, one per vertex output for an elementwise expression and one otherwise, and ``outsym`` their names. ``observed`` pairs each edge observable's name with its statements.
    """
    import re

    from tvbo.specify.equations.inlining import referenced

    declared = {str(name): getattr(p, "value", None) for name, p in (coupling.parameters or {}).items()}
    pre = _rhs(coupling.pre_expression) or "x_j - x_i"
    post = _rhs(coupling.post_expression)
    post = None if post in (None, "gx") else post
    observables = list((getattr(coupling, "observed", None) or {}).values())
    observed = [_rhs(getattr(obs, "equation", None)) for obs in observables]
    weight = next((name for name in ("w", "weight") if name not in declared), None)
    if weight is None:
        raise NotImplementedError(
            f"coupling {coupling.name} declares both `w` and `weight`, and the NetworkDynamics.jl templates carry the connectome weight on an edge parameter of one of those names."
        )
    if referenced([weight], pre, *observed):
        raise NotImplementedError(
            f"coupling {coupling.name} reads `{weight}` without declaring it, and `{weight}` is the connectome weight the NetworkDynamics.jl templates give every edge, so the connection would be weighted twice. "
            "Declare the parameter, or rename the symbol."
        )
    on_edge = set(referenced(declared, pre, *observed))
    on_node = referenced(declared, post)
    post, post_states = node_expression(post, coupling, model) if post else (None, [])
    edge_parameters = [(name, value) for name, value in declared.items() if name in on_edge or name not in on_node]
    carried = [name for name, _ in edge_parameters] + [weight]
    declared_outsym = [str(s) for s in (getattr(coupling, "outsym", None) or [])]
    if _is_julia_body(pre):
        body = [line.strip() for line in pre.strip().splitlines()] + [f"e_dst .*= {weight}"]
        written = [int(k) for k in re.findall(r"e_dst\[(\d+)\]", pre)]
        if not declared_outsym and not written:
            raise NotImplementedError(
                f"coupling {coupling.name}'s pre_expression is a Julia edge body that writes no `e_dst[k]`, so the number of values it sends along each edge is unknown. Declare them as the coupling's `outsym`."
            )
        outdim = len(declared_outsym) or max(written)
    else:
        julia, elementwise = edge_expression(pre, coupling, model, carried)
        body = [f"e_dst .= {weight} .* ({julia})" if elementwise else f"e_dst[1] = {weight} * ({julia})"]
        outdim = len(sent_states(model, coupling)) if elementwise else 1
    if declared_outsym and len(declared_outsym) != outdim:
        raise NotImplementedError(
            f"coupling {coupling.name} names {len(declared_outsym)} outputs, {declared_outsym}, and its pre_expression sends {outdim} value(s) along each edge."
        )
    outsym = declared_outsym or (["coupling"] if outdim == 1 else [f"flow_{s}" for s in sent_states(model, coupling)])
    observed_bodies = []
    for k, (obs, text) in enumerate(zip(observables, observed, strict=True), start=1):
        if _is_julia_body(text):
            observed_bodies.append((str(obs.name), [line.strip() for line in text.splitlines()]))
            continue
        julia, elementwise = edge_expression(text, coupling, model, carried)
        if elementwise:
            raise NotImplementedError(
                f"coupling {coupling.name}'s observable {obs.name} is elementwise over the vertex outputs, and an edge observable holds one value."
            )
        observed_bodies.append((str(obs.name), [f"obsout[{k}] = {julia}"]))
    return {
        "weight": weight,
        "edge_parameters": edge_parameters + [(weight, 1.0)],
        "edge_body": body,
        "outdim": outdim,
        "outsym": outsym,
        "observed": observed_bodies,
        "post": post,
        "post_function": f"{coupling.name}_post",
        "post_states": post_states,
        "post_parameters": [(name, f"{coupling.name}_{name}", declared[name]) for name in on_node],
    }


class NetworkDynamicsAdapter(BaseAdapter):
    """Adapter for running SimulationExperiment via NetworkDynamics.jl (pyjulia).

    Inherits metadata processing from BaseAdapter. The prepare_context() method pre-computes all template variables so Mako templates stay clean.
    """

    TEMPLATE = "tvbo-nd-experiment.jl.mako"

    @staticmethod
    def node_state(node, dynamics) -> dict:
        """*node*'s declared initial values, ``{state: value}``: its ``state`` entries, else its legacy ``initial_state``, read in the order *dynamics* declares its states."""
        declared = getattr(node, "state", None) or []
        entries = declared.items() if isinstance(declared, dict) else ((None, entry) for entry in declared)
        values = {}
        for key, entry in entries:
            name, value = slot_of(entry, "name", key), value_of(entry)
            if name is not None and value is not None:
                values[str(name)] = value
        if not values:
            legacy = getattr(node, "initial_state", None) or []
            values = {name: value for name, value in zip(dynamics.state_variables, legacy, strict=False) if value is not None}
        return values

    # ── Code generation ──────────────────────────────────────────────────

    def node_rows(self) -> dict[int, int]:
        """``{Node.id: row}``, the 0-based position of each node's vertex, through `Network.node_index_map`, the resolution `listed_edges` and `Network.matrix` apply, so a node whose id is not its position lands on the vertex its edges address."""
        network = getattr(self.experiment, "network", None)
        return network.node_index_map() if network is not None else {}

    def connectome(self, ctx: dict) -> tuple[np.ndarray, bool]:
        """The weight matrix the template integrates, target-by-source, and whether it is the undirected graph of a library generator, whose edges pair into lines.

        It is `Network.matrix("weight")` with its declared transforms, which holds whatever the network was built from: listed edges, a data file, a matrix, or a generator the `Network` resolves, a curated library generator (Barabási–Albert, Watts–Strogatz, …, one with a ``networkx`` binding) among them, built in Python by `tvbo.specify.elaboration.generators.catalog.library_weights` with its seed rather than by Graphs.jl's own random generators in the emitted script, so the graph is one Python chose and can name edge by edge.
        """
        network = self.experiment.network
        generator = ctx["graph_gen"] if ctx["has_graph_generator"] else None
        library = (
            generator is not None
            and getattr(generator, "builder", None) is None
            and curated_binding(generator.type, "networkx") is not None
        )
        weights = network.matrix("weight", format="dense")
        return None if weights is None else np.asarray(weights, dtype=float), library and not getattr(
            generator, "directed", False
        )

    def graph_layout(self, ctx: dict) -> dict:
        """The graph the template builds, a `SimpleDiGraph` in every form, and the weight and parameters of each of its edges in the order ``edges(g)`` visits them.

        The graph is the one the Python `Network` holds (`connectome`), the graph every other backend integrates. ``graph_form`` is ``listed`` for a network listing at most `LISTED_EDGE_LIMIT` edges and no generator, whose ``graph_edges`` the template adds one by one as ``(source, target)`` rows; ``uncoupled`` where no coupling runs over the edges or one node has none, whose nodes the template gives an edge to themselves that sends zero; and ``matrix`` for every other network, built from the matrix literal ``weight_matrix`` (source-by-target) as ``SimpleDiGraph(SimpleWeightedDiGraph(W))`` over its nonzero entries, so a network without a connection is one without edges. Every form is directed, so the one `Directed` edge model serves every coupling and each node receives only what its incoming edges send: an undirected edge is both directions, as `Network.matrix` mirrors it. The edges are laid out in the order Graphs.jl visits a `SimpleDiGraph`'s edges, by source and then target, whatever order they were declared in.

        ``edge_weights`` and ``edge_parameters`` follow that order, so position ``k`` is the ``k``-th edge ``edges(g)`` yields. A weight is read off the connectome at ``[target, source]`` and goes onto the coupling's weight parameter (`coupling_split`). Any other parameter a listed edge declares lands at each position its edge occupies, the last declaration winning as it does in the matrix; one naming a parameter the edge model does not carry, the weight, a parameter only the post-expression reads or one the coupling does not declare, is refused, and so is one on a network whose graph a generator builds. ``event_edges``, ``edge_event_names`` and ``line_partners`` place the events attached to edges (`edge_events`), over the lines of the undirected listed edges or of an undirected generated graph.
        """
        listed = ctx["listed_edges"]
        generated = bool(ctx["has_graph_generator"])
        form = "uncoupled"
        if ctx["edge_split"] is not None:
            if listed and not generated and len(listed) <= LISTED_EDGE_LIMIT:
                form = "listed"
            elif ctx["n_nodes"] > 1 or generated:
                form = "matrix"
        layout = {"graph_form": form, "graph_edges": [], "edge_weights": None, "edge_parameters": [], "weight_matrix": None}
        placed = [
            (
                i,
                j,
                edge,
                {name: value for name, value in parse_node_parameters(edge).items() if name != "weight" and value is not None},
            )
            for i, j, edge in listed
        ]
        declared = sorted({name for *_, params in placed for name in params})
        split = ctx["edge_split"]
        if split is not None:
            carried = {name for name, _ in split["edge_parameters"]}
            uncarried = [name for name in declared if name == split["weight"] or name not in carried]
            if uncarried:
                raise NotImplementedError(
                    f"the edges declare a per-edge {', '.join(uncarried)}, which the NetworkDynamics.jl edge model does not carry: "
                    f"`{split['weight']}` is set from the connectome weight, a parameter only the post-expression reads is applied at the node, once, to the summed input, "
                    f"and the edge model carries only the coupling's own parameters ({', '.join(sorted(carried))}). "
                    "Declare the connection strength as the edge's `weight`, and a post-expression parameter on the coupling."
                )
        if generated and declared:
            raise NotImplementedError(
                f"the NetworkDynamics.jl templates build this network's graph from its graph_generator, not from its listed edges, "
                f"so the per-edge {', '.join(declared)} those edges declare has no edge to land on. "
                "Declare the connectome as listed edges or as a weight matrix."
            )
        if form == "uncoupled":
            layout.update(self.edge_events(ctx["all_events"], [], [], []))
            return layout

        weights, generated_lines = self.connectome(ctx)
        if form == "matrix":
            layout["weight_matrix"] = sender_row(weights)
            sources, targets = np.nonzero(layout["weight_matrix"])
            order = list(zip(sources.tolist(), targets.tolist(), strict=True))
        else:
            order = sorted({pair for i, j, edge, _ in placed for pair in _graph_edges(i, j, edge)})
        layout["graph_edges"] = order
        layout["edge_weights"] = [float(weights[j, i]) for i, j in order]
        position = {pair: k for k, pair in enumerate(order, start=1)}
        occupied = [[position[pair] for pair in _graph_edges(i, j, edge) if pair in position] for i, j, edge, _ in placed]
        values = {}
        for (*_, params), positions in zip(placed, occupied, strict=True):
            for k in positions:
                values.update(((k, name), value) for name, value in params.items())
        layout["edge_parameters"] = [(k, name, value) for (k, name), value in sorted(values.items())]
        if generated_lines:
            lines = [[position[(i, j)], position[(j, i)]] for i, j in order if i < j and (j, i) in position]
        else:
            lines = [
                positions
                for (*_, edge, _), positions in zip(placed, occupied, strict=True)
                if not edge.directed and len(positions) == 2
            ]
        layout.update(self.edge_events(ctx["all_events"], [edge for *_, edge, _ in placed], occupied, lines))
        return layout

    @staticmethod
    def edge_events(events, edges, occupied, lines) -> dict:
        """Where the events attached to edges land, over the listed *edges* whose graph positions are *occupied* and the undirected *lines*, each a pair of graph positions.

        ``event_edges`` maps a target naming one listed edge to the graph position of its declared direction, ``source → target``: the edge whose ``label`` it is, or, as ``edge_<n>``, the ``n``-th listed edge counted from 1 in declaration order. ``edge_event_names`` are the events attached to edges, through such a target or ``all_edges``. The templates lower continuous and preset-time events on edges and nothing else, so an event of another type, one targeting a node or the experiment, and an ``edge_<n>`` naming no listed edge with a place in the graph are refused rather than dropped.

        An undirected line is two directed edges, and a callback changes only the component it runs on, so where an edge event is declared ``line_partners`` maps each direction of every line to the other: the template copies an edge affect's parameter changes onto the partner, and the line trips as the one edge it was declared as. A callback on the partner as well would fire a second time at the same instant and save a second pair of points there.
        """
        from tvbo.specify.elaboration.connections import edge_index

        targets, names = {}, []
        for event, _ in events:
            target = getattr(event, "target_component", None)
            kind = str(getattr(event.event_type, "text", event.event_type))
            k = edge_index(target, edges)
            if kind not in ("continuous", "preset_time") or (target != "all_edges" and k is None):
                raise NotImplementedError(
                    f"event {event.name} is a {kind} event targeting {target}, and the NetworkDynamics.jl templates lower continuous and preset_time events on edges only: "
                    f"`target_component` names an edge's label, `edge_<n>` or `all_edges`. Run it on a backend that lowers it, or drop it from the experiment."
                )
            if k is not None and (not 0 <= k < len(edges) or not occupied[k]):
                raise NotImplementedError(
                    f"event {event.name} targets {target}, which names no listed edge the NetworkDynamics.jl graph carries: "
                    f"`edge_<n>` is the n-th of the {len(edges)} listed edges, counted from 1. Declare the edge in `network.edges`, or target `all_edges`."
                )
            if k is not None:
                targets[str(target)] = occupied[k][:1]
            names.append(str(event.name))
        partners = {a: b for pair in lines for a, b in (pair, pair[::-1])} if names else {}
        return {"event_edges": targets, "edge_event_names": names, "line_partners": dict(sorted(partners.items()))}

    def holds_coupling(self) -> bool:
        """Whether each vertex holds the input its edges send across the stages of a step, as ``coupling_evaluation: per_step`` declares.

        NetworkDynamics.jl evaluates the edges inside the vector field, so a solver of several stages re-evaluates the coupling at each of them, which is ``per_stage``. For ``per_step``, the schema's default, each vertex reads its input off parameters instead, which a callback sets from the edges at the start of every step (`hold_rows`). A single-stage method, ``Euler`` whether it integrates an ODE or, as ``EM``, an SDE (`sde_solver`), sees the step's start either way, and a single node has no edge to hold (`coupling_evaluation_in_effect`).
        """
        from tvbo.specify.elaboration.coupling import coupling_evaluation_in_effect
        from tvbo.specify.elaboration.nodes import declared_node_count

        integration = getattr(self.experiment, "integration", None)
        return coupling_evaluation_in_effect(integration, declared_node_count(self.experiment.network)) == "per_step"

    @staticmethod
    def vertex_layout(model, coupling, outsym: list[str], hold: bool, inputs: dict[str, int]) -> dict:
        """How a vertex of *model* meets the edges of *coupling*, which send it the inputs *outsym*: the ``outputs`` it sends (`sent_states`) as the ``mask`` its `StateMask` selects, the ``insym`` naming its inputs, the ``held`` parameters it reads them from where it holds its input (`holds_coupling`), and the ``inputs``, the row of the edges' summed output each coupling input reads (`edge_inputs`).

        The inputs are named wherever a vertex holds them, since the callback finds each vertex's input by name, and wherever the model has more than one coupling input and the coupling names its outputs.
        """
        outputs = sent_states(model, coupling)
        order = list(model.state_variables)
        rows = [order.index(s) + 1 for s in outputs]
        mask = (
            f"{rows[0]}:{rows[-1]}" if rows == list(range(rows[0], rows[0] + len(rows))) else f"[{', '.join(map(str, rows))}]"
        )
        named = hold or (len(model.coupling_inputs or {}) > 1 and bool(getattr(coupling, "outsym", None)))
        return {
            "outputs": outputs,
            "mask": mask,
            "insym": outsym if named else None,
            "held": [f"held_{s}" for s in outsym] if hold else [],
            "inputs": inputs,
        }

    @staticmethod
    def edge_inputs(model, couplings) -> dict[str, int]:
        """The row of the edges' summed output each coupling input of *model* reads, as `tvbo.specify.elaboration.coupling.wiring` wires it, the edges carrying the first of *couplings*; an input no coupling feeds reads none.

        Raises:
            NotImplementedError: An input another of *couplings* feeds: the NetworkDynamics.jl templates place one coupling on the network's edges.
        """
        from tvbo.specify.elaboration.coupling import wiring

        edge = next(iter(couplings), None)
        fed = wiring(model, couplings)
        elsewhere = {name: feed.coupling for name, feed in fed.items() if feed.coupling != edge}
        if elsewhere:
            raise NotImplementedError(
                f"the coupling inputs {sorted(elsewhere)} of {model.name} are fed by the couplings {sorted(set(elsewhere.values()))}, and the NetworkDynamics.jl templates place one coupling, {edge}, on the network's edges. Run it on tvboptim or python."
            )
        return {name: feed.index for name, feed in fed.items()}

    def prepare_context(self) -> dict:
        """The shared context, plus each coupling's split between edge and node (`coupling_split`), the graph the template builds (`graph_layout`), each node's vertex row (`node_rows`) and declared initial values (`node_state`), how each dynamics' vertex meets the edges (`vertex_layout`), and whether the network needs its component models copied per index.

        ``coupling_splits`` is keyed like ``all_couplings``, and ``edge_split`` is the default coupling's, the one on the network's edges and so the one whose post-expression every vertex applies and whose ``outdim`` and ``outsym`` size the vertices' input. ``hold_coupling`` is `holds_coupling`, ``hold_rows`` the vertex rows, 1-based, whose input the callback holds, every vertex with dynamics of its own, and ``held_inputs`` pairs each input's name with the parameter it is held on.

        ``node_overrides`` holds the ``(row, name, value)`` triples, rows 1-based, a homogeneous network sets over its model's defaults and samples: under ``states`` each node's declared initial values, under ``parameters`` its declared parameter values, each restricted to the names the model declares, as on tvboptim.

        ``initial_draws`` holds, per dynamics, the Julia that draws each state variable declaring a distribution (`initial_state_draws`), so an initial state is drawn by `initial_state_distribution`, the one definition of that draw, and refused where it refuses.

        ``recorded_rows`` maps each state variable to the vertex rows, 1-based, that hold it, ``node_labels`` names every vertex row and ``edge_outputs`` lists what an edge outputs or observes, all for what the script reports of its run.

        ``dealias`` is set wherever the template gives one component a value the others do not carry as a model default: per-node dynamics, events, and every ``set_default!`` a fixpoint search is seeded with. A stochastic network's ``solver_method`` is the StochasticDiffEq.jl solver of its declared method (`julia_sde_solver`), which refuses a method with no stochastic counterpart.
        """
        from tvbo.generate.backends.julia.model import julia_sde_solver

        ctx = super().prepare_context()
        model = ctx["model"]
        if ctx["is_stochastic"]:
            ctx["solver_method"] = julia_sde_solver(declared_integration(self.experiment.integration, "method"))
        ctx["initial_draws"] = {name: initial_state_draws(dyn, ctx["dist_seed"]) for name, dyn in ctx["dynamics_dict"].items()}
        ctx["coupling_splits"] = {key: coupling_split(c, model) for key, c in ctx["all_couplings"].items()}
        split = ctx["edge_split"] = next(iter(ctx["coupling_splits"].values()), None)
        if split is not None:
            ctx["outdim"], ctx["outsym_names"] = split["outdim"], split["outsym"]
        ctx.update(self.graph_layout(ctx))
        ctx["node_rows"] = rows = self.node_rows()
        dynamics = {node.id: ctx["dynamics_dict"][ctx["node_dynamics_map"].get(node.id, model.name)] for node in ctx["nodes"]}
        ctx["node_states"] = {
            node_id: self.node_state(node, dynamics[node_id]) for node_id, node in ((n.id, n) for n in ctx["nodes"])
        }
        for name, dyn in ctx["dynamics_dict"].items():
            unknown = [state for state in (split or {}).get("post_states", []) if state not in dyn.state_variables]
            if unknown and not self.is_static(dyn) and self.edge_inputs(dyn, ctx["all_couplings"]):
                raise NotImplementedError(
                    f"the network's post-expression reads {', '.join(unknown)} at the target node, and dynamics {name!r} has no such state variable."
                )
        ctx["hold_coupling"] = hold = self.holds_coupling()
        ctx["vertex_layouts"] = {
            name: self.vertex_layout(
                dyn, ctx["coupling"], ctx["outsym_names"], hold, self.edge_inputs(dyn, ctx["all_couplings"])
            )
            for name, dyn in ctx["dynamics_dict"].items()
            if not self.is_static(dyn)
        }
        dynamic = sorted(rows[node_id] + 1 for node_id, dyn in dynamics.items() if not self.is_static(dyn))
        ctx["hold_rows"] = "1:nv(g)" if len(dynamic) == ctx["n_nodes"] else f"[{', '.join(map(str, dynamic))}]"
        ctx["held_inputs"] = [(name, f"held_{name}") for name in ctx["outsym_names"]] if hold else []
        nodes = sorted(ctx["nodes"], key=lambda node: rows[node.id])
        ctx["node_overrides"] = {
            "states": [
                (rows[n.id] + 1, name, value)
                for n in nodes
                for name, value in ctx["node_states"][n.id].items()
                if name in model.state_variables
            ],
            "parameters": [
                (rows[n.id] + 1, name, value)
                for n in nodes
                for name, value in parse_node_parameters(n).items()
                if name in model.parameters and value is not None
            ],
        }
        variables = dict.fromkeys(name for node in ctx["nodes"] for name in dynamics[node.id].state_variables or {})
        ctx["recorded_rows"] = {
            name: sorted(rows[node_id] + 1 for node_id, dyn in dynamics.items() if name in (dyn.state_variables or {}))
            for name in variables
        }
        ctx["node_labels"] = self.node_labels(ctx)
        observed = [getattr(item, "name", str(item)) for items in ctx.pop("coupling_observed").values() for item in items]
        ctx["edge_outputs"] = list(dict.fromkeys([*ctx["outsym_names"], *observed]))
        ctx["dealias"] = bool(ctx["is_heterogeneous"] or ctx["has_events"] or ctx["find_fixpoint"])
        return ctx

    @staticmethod
    def node_labels(ctx: dict) -> list[str]:
        """The names of the nodes a run reports, one per vertex row: each node's label, as tvboptim and TVB label theirs, or ``node_<id>``, `Network.graph`'s name for it, where the node declares none, and ``node_<row>`` for a row no declared node occupies."""
        rows = ctx["node_rows"]
        by_row = {rows[node.id]: node.label or f"node_{node.id}" for node in ctx["nodes"] if node.id in rows}
        return [str(by_row.get(row, f"node_{row}")) for row in range(ctx["n_nodes"])]

    def refuse_undrawn_starts(self) -> None:
        """Raise where the emitted Julia would not draw a per-node parameter start as it is declared.

        The template draws a dynamics parameter per node, uniform on its distribution's `domain`, when it sets the initial state. Refused, by name: a declaration no backend can draw (`start_draw`), a second definition of the parameter's value (`refuse_second_definition`), a family other than uniform, and a steady-state search, which sets no initial state.
        """
        execution = self.get_execution_info()
        starts = [start for start in parameter_starts(self.experiment) if start.kind == StartKind.NODE]
        families = {start.label: start_draw(start, execution["random_seed"])[0] for start in starts}
        for start in starts:
            refuse_second_definition(start, self.experiment)
        other = [
            f"{label}, declared as a {family.replace('_', ' ')}," for label, family in families.items() if family != "uniform"
        ]
        if other:
            raise NotImplementedError(
                f"the NetworkDynamics.jl templates draw a per-node parameter uniform on its distribution's `domain` and from no other family, so {'; '.join(other)} would be drawn uniform. "
                "Declare Uniform, or run the experiment on tvboptim."
            )
        if starts and execution["find_fixpoint"]:
            raise NotImplementedError(
                f"the NetworkDynamics.jl templates draw a per-node parameter when they set the initial state, which a steady-state search skips, so {'; '.join(families)} would run at one constant on every node. "
                "Integrate the network, or run the experiment on tvboptim."
            )

    def refuse_seed_mismatch(self) -> None:
        """Raise where two distributions the emitted Julia draws resolve to different seeds.

        The module draws every declared distribution, initial conditions and parameters alike, from one `MersenneTwister` seeded once, with the first own `seed` it finds, else `execution.random_seed`. A distribution keyed by any other seed would be drawn from that one stream, so the seed it resolves to (`distribution.seed`, else the run's) would not key it.
        """
        from tvbo.specify.elaboration.distributions import collect_param_distributions, collect_sv_distributions

        run_seed = self.get_execution_info()["random_seed"]
        seeds = {}
        for name, dyn in self.build_dynamics_dict().items():
            drawn = [(f"state variable {sv.name!r}", d) for _, sv, d in collect_sv_distributions(dyn)]
            drawn += [(f"parameter {p_name!r}", d) for p_name, _, d in collect_param_distributions(dyn)]
            for what, d in drawn:
                own = getattr(d, "seed", None)
                seeds[f"{what} of dynamics {name!r}"] = run_seed if own is None else int(own)
        if len(set(seeds.values())) > 1:
            raise NotImplementedError(
                "the NetworkDynamics.jl module draws every declared distribution from one random stream seeded once, and "
                + ", ".join(f"{label} resolves to seed {seed}" for label, seed in seeds.items())
                + ". Give them one seed (`distribution.seed`, else `execution.random_seed`), or run the experiment on tvboptim."
            )

    def refuse_unrenderable(self) -> None:
        """Raise where the emitted Julia would quietly integrate something other than what was declared.

        A fixpoint search solves the network's vector field for its steady state, where a coupling held per step (`holds_coupling`) is a parameter no step has set yet, so ``find_fixpoint`` under ``coupling_evaluation: per_step`` is refused as well. Refusing is the same contract the Brian2 adapter states for the forms it cannot lower: a clear error beats a plausible answer to a different question.
        """
        self.refuse_undrawn_starts()
        self.refuse_seed_mismatch()
        if self.get_execution_info()["find_fixpoint"] and self.holds_coupling():
            raise NotImplementedError(
                "execution.find_fixpoint searches the steady state of the network's vector field, and under integration.coupling_evaluation: per_step "
                "NetworkDynamics.jl reads each vertex's coupling off parameters a callback sets once per step, which no step has set when the search runs. "
                "Declare coupling_evaluation: per_stage, which a steady state does not distinguish from per_step, or integrate by Euler."
            )
        super().refuse_unrenderable()
