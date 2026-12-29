"""The network as tvboptim's graph: how it is held, its delays in steps, and the matrices and node vectors a program embeds."""

import inspect
import re
from typing import Any

from tvbo.specify.elaboration.connections import edge_label
from tvbo.specify.elaboration.elaborate import network_writers
from tvbo.specify.elaboration.pipeline import pipeline_step_name
from tvbo.specify.records import as_list, keyed_items, slot_of


def graph_selection(network, has_delay: bool) -> tuple[bool, bool]:
    """Pick the tvboptim graph type for a (possibly delayed) network, by the source `Network.delay_source` names for its delays.

    Returns ``(use_length_graph, use_delay_graph)``:

    - **delays the network states** (`Network.states_delays`: a ``delay`` layer, a transform on ``delay``, or a delay on its explicit edges) → a delay graph over `Network.integrated_delays`, whatever else the network measures → ``(False, True)``.
    - **otherwise** → ``DenseLengthGraph`` (delays = lengths / conduction_speed, so the conduction speed is a live, sweepable and differentiable graph leaf) → ``(True, False)``.
    - **no delays** (``has_delay`` False) → ``DenseGraph`` → ``(False, False)``.
    """
    if not has_delay:
        return False, False
    use_delay_graph = network.states_delays()
    return not use_delay_graph, use_delay_graph


def refuse_interpolated_delay_function(network, every_coupling: bool = False) -> None:
    """Raise where a coupling of *network* reads between two stored steps of its history (`interpolate_delays`, or *every_coupling* for a caller that switches it on for all of them) and the network rewrites its ``delay`` by a transform.

    The function is evaluated once before the graph is built, a rounding for one, and has no slope for an interpolated delay to follow. A stored ``delay`` layer is read as it is and passes.
    """
    from tvbo.specify.elaboration.connections import network_couplings

    transforms_for = slot_of(network, "transforms_for", None)
    if not callable(transforms_for) or not transforms_for("delay"):
        return
    named = [
        str(name) for name, coupling in network_couplings(network).items() if slot_of(coupling, "interpolate_delays", False)
    ]
    if not (named or every_coupling):
        return
    asked = (
        f"coupling {', '.join(named)} declares interpolate_delays"
        if named
        else "interpolate_delays is asked of every delayed coupling"
    )
    raise NotImplementedError(
        f"{asked}, and {network} declares a transform on `delay`, which is evaluated once before the graph is built and has no slope for an interpolated delay to follow. "
        "Drop interpolate_delays, or store the delays as a `delay` layer."
    )


def length_clock_factor(experiment) -> float:
    """The factor that brings tract lengths onto the integration's clock, so that length over conduction speed is a delay on it (`SimulationExperiment.derived_delay_clock_factor`).

    The graph's ``lengths`` leaf holds lengths on that clock and its ``speed`` leaf the speed as declared, so a swept or fitted conduction speed stays in its own unit. Every writer of the ``lengths`` leaf scales by this factor: `create_network`, a grid exploration axis on the tract lengths, and each trial's realisation of a network built anew per trial; a writer that does not (`_unscaled_writers`) is refused where the factor is not 1. With such a writer the units alone decide the factor (`Network.length_over_speed_factor`), since the lengths the run integrates are not the ones the network holds when it is rendered.
    """
    from tvbo.specify.methods.network.trials import realised_per_trial

    network = slot_of(experiment, "network", None)
    if not (realised_per_trial(network) or network_writers(experiment, ("length",))):
        return experiment.derived_delay_clock_factor()
    factor = network.length_over_speed_factor(experiment._clock())
    _refuse_unscaled(
        experiment,
        "lengths",
        factor,
        f"the units of {network} state tract length over conduction speed",
        "Sweep the tract lengths on a grid, state the conduction speed in distance per unit of the integration's clock, or integrate in the unit length over speed gives.",
    )
    return factor


def edge_delay_clock_factor(experiment) -> float:
    """The factor that brings a delay stated on an edge, in the network's time unit, onto the integration's clock (`Network.edge_delay_clock_factor`), which the graph's ``delays`` leaf is on; a grid exploration axis on ``network.edges.delay`` is scaled by it, and a writer that does not scale (`_unscaled_writers`) is refused where it is not 1."""
    network = experiment.network
    factor = network.edge_delay_clock_factor(experiment._clock())
    _refuse_unscaled(
        experiment,
        "delays",
        factor,
        f"{network} states its delays",
        "Sweep the delays on a grid, or integrate in the network's time unit.",
    )
    return factor


def _refuse_unscaled(experiment, leaf: str, factor: float, stated: str, remedy: str) -> None:
    """Raise, naming each, where the graph's *leaf* has writers that do not scale it (`_unscaled_writers`) and *factor* is not 1; *stated* says what states the unit, *remedy* what to do instead."""
    if factor != 1.0 and (unscaled := _unscaled_writers(experiment, leaf)):
        raise NotImplementedError(
            f"{', '.join(unscaled)}: {stated} in a time unit that is {factor:g} units of the integration's clock, and these would set or report the {leaf} on that clock rather than in the unit the network states, as a grid axis is scaled. {remedy}"
        )


def restarts_over_a_branch(experiment) -> bool:
    """Whether *experiment* restarts over another experiment's recorded branch (``initial_state: {method: from_experiment, source_point: branch}``), so that each exploration cell is seeded from one branch point."""
    initial = slot_of(experiment, "initial_state", None)
    return (
        str(slot_of(initial, "method", None) or "") == "from_experiment"
        and str(slot_of(initial, "source_point", None) or "") == "branch"
    )


def bypasses_grid(experiment, exploration) -> bool:
    """Whether *exploration* runs a body that never reaches the grid binding: a strategy other than ``grid`` (``nsga2``, ``adiabatic_scan``), a sequential scan (``sweep_seeding: from_previous``), or a restart over a recorded branch (`restarts_over_a_branch`)."""
    return (
        restarts_over_a_branch(experiment)
        or str(slot_of(exploration, "strategy", None) or "grid") != "grid"
        or str(slot_of(exploration, "sweep_seeding", None) or "") == "from_previous"
    )


def refuse_undrawn_cells(experiment, exploration, drawn: bool) -> None:
    """Refuse an *exploration* of *experiment* that declares ``sweep_seeding: redrawn`` where no cell would open from a draw of its own.

    That is a sweep without axes, whose trials draw their own already, one whose body never reaches the grid binding (`bypasses_grid`), an experiment whose `initial_state` starts every cell from a state reached before, and one no initial state of which is left to a draw, which *drawn* says.
    """
    method = str(slot_of(slot_of(experiment, "initial_state", None), "method", None) or "")
    if not slot_of(exploration, "space", None):
        reason = "it sweeps no axis, and the trials of an ensemble draw their own initial states already"
    elif bypasses_grid(experiment, exploration):
        reason = "its strategy or initial state runs a body that opens no cell from a draw"
    elif method in ("from_working_point", "from_experiment"):
        reason = f"`initial_state: {{method: {method}}}` starts every cell from the one state reached before the sweep"
    elif not drawn:
        reason = "no state variable declares a `distribution` its initial state is drawn from, or the nodes' own `state` replaces every draw"
    else:
        return
    raise ValueError(
        f"exploration {slot_of(exploration, 'name', None)!r}: `sweep_seeding: redrawn` draws the initial state of every cell anew, but {reason}."
    )


def _unscaled_writers(experiment, leaf: str) -> list[str]:
    """The writers of the graph's per-edge *leaf* (``lengths`` or ``delays``) that do not keep its values in the unit the network states, each named for a message: an axis of an exploration that bypasses the grid binding (`bypasses_grid`), which sets the leaf as stated, and a free parameter on the leaf, whose fitted values and history the result reports as the leaf holds them."""
    return network_writers(
        experiment,
        ({"lengths": "length", "delays": "delay"}[leaf],),
        sweeps=lambda exploration: bypasses_grid(experiment, exploration),
    )


def refuse_unrenderable_declared_delays(experiment) -> None:
    """Raise where *experiment* runs a network that states its delays (`Network.states_delays`) and the statement cannot be read, or leaves no room for something else the experiment asks.

    The emitted graph of such a network holds the stated delays themselves, computed once before it is built. A declared delay (`Network.declares_delays`) is read here once as the experiment integrates it (`SimulationExperiment.network_delays`): a ``delay`` layer in a unit that is no time, or one without values, is refused where the code is rendered and not met as an undelayed run. A layer read through a ``used:`` reference has no values until a run binds it and is read then. A network that declares its delays and is built anew for each trial (``realisation: trial``) is refused, because every trial would integrate the delays read from the first realisation. A `network.conduction_speed` or tract-length exploration axis, or a fitted conduction speed or tract length, would write a graph leaf that does not exist and move nothing, whether the delays are declared or stated on the edges. And a transform on ``delay`` under `interpolate_delays` is refused by `refuse_interpolated_delay_function`. A network that states no delay is not asked anything, and neither is one none of whose couplings is delayed, since nothing then reads a delay.
    """
    from tvbo.specify.elaboration.connections import network_couplings
    from tvbo.specify.methods.network.trials import realised_per_trial

    network = slot_of(experiment, "network", None)
    states_delays = slot_of(network, "states_delays", None)
    if not (callable(states_delays) and states_delays()):
        return
    if not any(slot_of(coupling, "delayed", False) for coupling in network_couplings(network).values()):
        return
    declared = network.delay_declaration()
    if declared is not None:
        if realised_per_trial(network):
            raise NotImplementedError(
                f"{network} declares its delays itself, by {declared}, and `realisation: trial`: the declared delays are read once before the graph is built, so every trial would integrate those of the first realisation. "
                "Drop `realisation: trial`, or drop the declaration to derive each trial's delays as length over conduction_speed."
            )
        if not network.delays_await_binding():
            experiment.network_delays()

    stated = " and ".join(s for s in ("a delay on its edges" if network.delay_source() == "edges" else None, declared) if s)
    asked = network_writers(experiment, ("conduction_speed", "length"))
    if asked:
        raise NotImplementedError(
            f"{', '.join(asked)}: {network} states its delays itself, by {stated}, so they do not follow the conduction_speed or the tract lengths while a run is under way. "
            f"Sweep or fit the delays themselves (network.edges.delay), or drop {stated} to derive them as length over conduction_speed."
        )
    refuse_interpolated_delay_function(network)


def graph_representation(network, use_length_graph: bool, has_weight_transforms: bool) -> str:
    """``"sparse"`` or ``"dense"``: the connectome representation the emitted code builds, from `Network.graph_representation` and what the network stores.

    ``sparse`` stores the connectome as BCOO so each coupling reduction is an O(nnz) edge-sum, and a companion holding the weights in csr or coo reaches the solver without a dense N x N ever being allocated. ``auto`` is sparse exactly when the stored weight matrix is sparse and nothing forces dense; ``dense`` is dense. Two things force dense: tract lengths, whose delays are ``lengths / conduction_speed`` recomputed on every pass and need ``DenseLengthGraph``'s live ``speed`` leaf, and declared weight ``transforms:``, which the emitted ``create_network`` applies as dense JAX algebra. Asked for explicitly against either, sparse is refused here rather than downgraded, since a silent downgrade discards the memory characteristic the recipe asked for.
    """
    asked = str(getattr(network, "graph_representation", None) or "auto")
    if asked == "sparse" and use_length_graph:
        raise ValueError(
            "network.graph_representation: sparse is not available for a network with tract lengths: delays are derived as lengths / conduction_speed on every forward pass, which requires DenseLengthGraph's live `speed` leaf (swept by a `network.conduction_speed` axis and differentiable), and tvboptim has no sparse length-graph counterpart. Either drop graph_representation to keep the live conduction speed, or supply explicit per-edge `delay` edge attributes instead of lengths, which sparse does support (SparseDelayGraph)."
        )
    if asked == "sparse" and has_weight_transforms:
        raise ValueError(
            "network.graph_representation: sparse is not available for a network with declared weight transforms: the emitted create_network applies them as dense algebra on the weights. Either drop graph_representation, or apply the transform to the stored matrix and drop `transforms:`."
        )
    if asked == "sparse":
        return "sparse"
    if asked == "dense" or use_length_graph or has_weight_transforms:
        return "dense"
    stored = getattr(network, "stored_format", None)
    return "sparse" if callable(stored) and stored("weight") not in (None, "dense") else "dense"


def emitted_graph(network, has_delay: bool | None = None) -> tuple[bool, bool, str]:
    """``(use_length_graph, use_delay_graph, representation)`` for *network*: the one decision the template and the run path share.

    The run path hands the emitted code its weights in the form the emitted graph takes — a BCOO for a sparse graph, a dense array otherwise — and the two cannot disagree because both ask here. *has_delay* is read off the network's couplings when not given.
    """
    from tvbo.specify.elaboration.connections import network_couplings

    if has_delay is None:
        has_delay = any(getattr(c, "delayed", False) for c in network_couplings(network).values())
    use_length_graph, use_delay_graph = graph_selection(network, has_delay)
    has_transforms = bool(weight_transform_codegen(network)[0])
    return use_length_graph, use_delay_graph, graph_representation(network, use_length_graph, has_transforms)


def _callable_wants(ref, argument: str, source_dir=None) -> bool:
    """Whether the transform callable *ref* points at declares *argument* by name.

    Mirrors ``Network._apply_transform`` exactly, because any difference means the kit and the runtime call the same callable with different arguments and quietly produce different matrices. That means two things beyond a plain signature lookup: ``network`` counts as wanted when the target declares ``**kwargs`` (the runtime injects it then too), and the import runs with the recipe's source dir on ``sys.path``, since a transform callable living beside the study YAML is the documented pattern and a bare import would answer False for it.

    An uninspectable target answers False: the render then emits the plain one-argument call it always did, rather than failing over a callable the kit may well resolve.

    Args:
        ref: The `Callable` reference declared on the transform.
        argument: Parameter name to test, ``"network"`` or ``"L"``.
        source_dir: The recipe's directory, put on the path for the import.
    """
    import importlib

    from tvbo.specify.methods.network.sources import source_dir_on_path

    try:
        with source_dir_on_path(source_dir):
            sig = inspect.signature(getattr(importlib.import_module(ref.module), ref.name))
    except Exception:
        return False
    if argument in sig.parameters:
        return True
    return argument == "network" and any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


_KIT_EDGE_ARRAYS = {"weight": "weights", "length": "distances"}
"""Edge attributes a generated kit holds, and the `create_network` argument holding each.

A kit is self-contained, so it can only bind the matrices it is handed. The runtime can
resolve any label through `Network.matrix()`; a transform naming one of the others is
refused at render time rather than emitted as a name the kit lacks.
"""


def weight_transform_codegen(network) -> tuple[list[tuple[str, list[str]]], list[str], bool, bool]:
    """Render `transforms:` targeting weight to JAX for inlining in the generated script.

    A transform is a `Function`, so both of its forms are lowered: an `equation:` renders through the very expression the runtime evaluates (`Network.transform_expression`, which folds any mask into the reductions it scopes), and a `callable:` renders as an import of that callable plus a call. The kit therefore applies the declared transform exactly as the runtime does, but visibly, on the RAW weights the generated `create_network` is handed — raw SC stays in the network file, the transform stays declared in the spec, and the operation is in the script rather than hidden in the tvbo runtime. This helper runs only at render time, inside the tvbo environment.

    Args:
        network: The `Network` whose transforms are being lowered.

    Returns:
        A `(transforms, const_env, needs_lengths, needs_network)` tuple. `transforms` is a list of `(jax_expr, chained_env)`; `chained_env` rebinds the transform's own target from the current `weights`, so a chain composes. `const_env` binds everything bound once — other edge matrices, per-node parameter vectors, imported callables, and each argument declared with `used:`, which the script reads by name from the arrays its run hands it (`run_experiment(network_data=...)`) rather than embedding. `needs_lengths` reports whether `create_network` has to be handed real lengths. `needs_network` reports whether it has to be handed the run's `Network` as `transform_network`: a callable that takes the `network` the runtime injects is called with that object, which the run passes in (`run_experiment(transform_network=...)`) rather than the script rebuilding one of its own.

    Raises:
        ValueError: If a transform equation names a symbol that is neither an edge attribute this kit holds, a declared per-node parameter, nor a substituted argument. Failing here beats emitting an undefined name into a kit that only dies once it reaches a cluster.
    """
    import numpy as np

    from tvbo.generate.printing.code import render_expression
    from tvbo.specify.elaboration.connections import edge_label, transform_target
    from tvbo.specify.elaboration.transforms import edge_symbols, emit_env

    _source_dir = getattr(network, "_source_dir", None)
    node_vectors = getattr(network, "node_parameter_vectors", {}) or {}
    if hasattr(network, "sourced_transform_arguments"):
        network.sourced_transform_arguments("weight")  # raises on a name bound to two references across the chain
    if hasattr(network, "sources_layer") and network.sources_layer("weight"):
        # A sourced weight layer has no values until a run names its subject; the node list gives its size.
        n_nodes = len(network.nodes or []) or None
    else:
        raw = network.matrix("weight", apply_transforms=False) if hasattr(network, "matrix") else None
        n_nodes = None if raw is None else raw.shape[0]
    weight_names = network._layer_names("weight")
    transforms: list[tuple[str, list[str]]] = []
    const_env: list[str] = []
    const_seen: set[str] = set()
    labels_used: set[str] = set()
    needs_network = False

    def _add_const(name: str, line: str) -> None:
        if name not in const_seen:
            const_env.append(line)
            const_seen.add(name)

    def _sourced(t) -> dict:
        """The transform *t*'s own ``used:`` arguments, as the runtime binds them (:meth:`Network._sourced_arguments`)."""
        return network._sourced_arguments(t) if hasattr(network, "_sourced_arguments") else {}

    def _resolver(t):
        sourced = _sourced(t)

        def resolve(name: str) -> str:
            if name in sourced:
                return f"_network_datum({name!r})"
            label = edge_label(name) or name
            kit_label = "weight" if str(label).lower() in weight_names else label
            source = _KIT_EDGE_ARRAYS.get(kit_label)
            if source is not None:
                labels_used.add(kit_label)
                return source
            if name in node_vectors:
                vec = np.asarray(node_vectors[name]).ravel()
                if n_nodes is not None and vec.shape[0] != n_nodes:
                    raise ValueError(
                        f"weight transform {transform_target(t)!r} uses per-node parameter "
                        f"{name!r} with {vec.shape[0]} values, but the network has {n_nodes} "
                        f"nodes. The runtime skips a mismatched vector; a kit would embed it "
                        f"and broadcast it against another subject's connectome."
                    )
                return f"jnp.asarray([{', '.join(repr(float(v)) for v in vec)}]).reshape(-1, 1)"
            if network.matrix(label) is not None:
                raise ValueError(
                    f"weight transform {transform_target(t)!r} reads edge attribute {label!r}, "
                    f"which a self-contained kit is not handed. A kit holds "
                    f"{', '.join(sorted(_KIT_EDGE_ARRAYS))}; the runtime can read any label."
                )
            raise ValueError(
                f"weight transform {transform_target(t)!r} references {name!r}, which is "
                f"neither an edge attribute nor a declared per-node parameter of this network. "
                f"Declare it as a Function argument, or add it to the network."
            )

        return resolve

    for t in network.transforms_for("weight"):
        c = getattr(t, "callable", None)
        if c is not None:
            alias = "_tf_" + re.sub(r"\W", "_", f"{c.module}.{c.name}")
            _add_const(alias, f"from {c.module} import {c.name} as {alias}")
            sourced = _sourced(t)
            args = "".join(
                f", {n}=_network_datum({str(n)!r})" if str(n) in sourced else f", {n}={getattr(a, 'value', None)!r}"
                for n, a in keyed_items(getattr(t, "arguments", None), "arguments")
            )
            if _callable_wants(c, "network", _source_dir):
                needs_network = True
                args += ", network=transform_network"
            if _callable_wants(c, "L", _source_dir):
                labels_used.add("length")
                _add_const("L", f"L = {_KIT_EDGE_ARRAYS['length']}")
                args += ", L=L"
            transforms.append((f"{alias}(weights{args})", []))
            continue

        exp = network.transform_expression(t)
        if exp is None:
            continue
        expr = render_expression(exp, format="jax")
        if "jsp." in expr:
            _add_const("jsp", "import jax.scipy as jsp")
        chained, constant = emit_env(edge_symbols(exp), _resolver(t), targets=weight_names)
        for line in constant:
            _add_const(line.split(" = ", 1)[0], line)
        transforms.append((expr, chained))
    return transforms, const_env, "length" in labels_used, needs_network


def classify_network_obs_inputs(obs_names: Any, observations: dict) -> tuple[list[str], list[str]]:
    """Split an algorithm's observations into the two kinds it is handed from outside the simulation.

    Returns ``(input_names, network_obs_inputs)`` in the order of *obs_names*: an observation declaring a ``data_source`` is a run-time input, and one whose first ``source`` is a ``network.observations.*`` or ``dataset.subject.*`` reference is a module-level constant that ``_bind_network_observations`` binds, which the algorithm is passed as well. Names absent from *observations* are skipped.
    """
    input_names: list[str] = []
    network_obs_inputs: list[str] = []
    for name in obs_names:
        obs = observations.get(name)
        if not obs:
            continue
        if getattr(obs, "data_source", None) is not None:
            input_names.append(name)
            continue
        src = getattr(obs, "source", None)
        if isinstance(src, (list, tuple)):
            src = src[0] if src else None
        if src is not None and hasattr(src, "name"):
            src = src.name
        if src and (str(src).startswith("network.observations.") or str(src).startswith("dataset.subject")):
            network_obs_inputs.append(name)
    return input_names, network_obs_inputs


def edge_const(label: str) -> str:
    """Module-constant identifier holding the embedded matrix for ``label``."""
    return "_network_edge_" + re.sub(r"\W", "_", label)


def _network_const_refs(experiment: Any, observer_params: bool = False) -> list:
    """Every value by which an observation may reference a network array, in declaration order.

    That is each observation's ``source`` entries and its pipeline-step argument values and, with ``observer_params``, the ``source`` of each of its observer (``dynamics``) parameters. The edge and node collectors both scan this one walk and keep the references they recognise.
    """
    refs: list = []
    for _name, obs in keyed_items(slot_of(experiment, "observations", None), "observations"):
        refs += as_list(slot_of(obs, "source", None))
        for stage in as_list(slot_of(obs, "pipeline", None)):
            refs += [slot_of(arg, "value", None) for _k, arg in keyed_items(slot_of(stage, "arguments", None), "arguments")]
        if observer_params:
            params = slot_of(slot_of(obs, "dynamics", None), "parameters", None)
            refs += [slot_of(p, "source", None) for _k, p in keyed_items(params, "parameters")]
    return refs


def collect_network_edge_arrays(experiment: Any) -> dict[str, list]:
    """Embed connectome matrices referenced by observations as ``{label: nested list}``.

    Scans every observation's ``source`` and every pipeline-step argument for a fully-qualified ``network.weight(s)``/``length(s)`` shortcut or explicit ``network.edges.<label>`` reference, resolving each to a dense matrix via ``Network.matrix()``. Covers derived and non-derived observations alike so the emitted constant serves both the observation-module source path and the experiment-module derived resolver. Raises if a referenced matrix is absent.
    """
    import numpy as np

    net = slot_of(experiment, "network", None)
    arrays: dict[str, list] = {}

    def add(val: Any) -> None:
        name = val if isinstance(val, str) else slot_of(val, "name", None)
        # Only fully-qualified `network.*` references embed a matrix; a bare `weight` would be a state variable, not the connectome.
        if not isinstance(name, str) or not name.startswith("network."):
            return
        lab = edge_label(name)
        if not lab or lab in arrays:
            return
        mat = net.matrix(lab, format="dense") if net is not None else None
        if mat is None:
            raise ValueError(
                f"An observation references {name} but the network has no {lab!r} "
                f"matrix to embed (Network.matrix({lab!r}) is None)."
            )
        arrays[lab] = np.asarray(mat, dtype=float).tolist()

    for ref in _network_const_refs(experiment):
        add(ref)
    return arrays


# Network node references (network.positions/instrength/labels → per-node vectors) Node-level analogue of the edge-matrix refs above: a callable argument or an observer (Observation.dynamics) parameter may reference a per-node vector derived from the network — its region centroids (for mesh building), its in-strength (weighted in-degree), or its region labels. Each embeds once as a module constant, exactly like a connectome matrix, so any backend consumes them without a live Network object.
_NETWORK_NODE_MEASURES = ("positions", "instrength", "labels")


def node_label(ref: Any) -> str | None:
    """Canonical per-node vector name for a ``network.<measure>`` reference, else None.

    Recognises ``network.positions`` (region centroids, ``(n_nodes, 3)``) and ``network.instrength`` (weighted in-degree, ``(n_nodes,)``). Accepts BOTH the fully-qualified ``network.positions`` form (observation source / collect scan) and the bare ``positions`` key :func:`parse_reference` yields (it splits ``network.X`` into ``('network', 'X')``) — mirroring ``edge_label``, so the emitted constant name and the resolved reference cannot disagree.
    Also accepts the explicit ``nodes.<attr>`` form for any attribute name — the node-side twin of ``edges.<label>`` — which resolves to a named per-node array carried by the network (node ``parameters``, or a ``nodes/<attr>`` dataset in the companion store).

    Returns None for everything else (edge matrices, state variables, ``network.observations.*``), which callers route through their normal path.
    """
    if not isinstance(ref, str):
        return None
    measure = ref[len("network.") :] if ref.startswith("network.") else ref
    if measure == "nodes.position":
        return "positions"  # legacy spelling, as in param_io._resolve_ref
    if measure.startswith("nodes."):
        return measure.split("nodes.", 1)[1] or None
    return measure if measure in _NETWORK_NODE_MEASURES else None


def node_const(label: str) -> str:
    """Module-constant identifier holding the embedded per-node vector for ``label``."""
    return "_network_node_" + re.sub(r"\W", "_", label)


def collect_network_node_arrays(experiment: Any) -> dict[str, list]:
    """Embed per-node vectors referenced by observations as ``{measure: nested list}``.

    Scans every observation's ``source``, its pipeline-step arguments, AND its observer (``dynamics``) parameters for a ``network.positions`` / ``network.instrength`` reference, resolving each once against the network:
    ``positions`` → ``Network.node_positions()``; ``instrength`` → the weighted in-degree ``matrix('weight').sum(axis=1)`` (row sum = incoming, the TVB/Koller convention, ``koller2024_networks.instrength_normalize``). Raises if a referenced vector cannot be built, or if it differs from trial to trial on a network realised per trial (:func:`tvbo.specify.sources.param_io.refuse_per_trial_read`), where one embedded vector would hold trial 0's in every trial.
    """
    from tvbo.specify.sources import param_io

    net = slot_of(experiment, "network", None)
    arrays: dict[str, list] = {}

    def _resolve(measure: str):
        return None if net is None else param_io.resolve_network_node(net, measure)

    def add(val: Any) -> None:
        name = val if isinstance(val, str) else slot_of(val, "name", None)
        lab = node_label(name)
        if not lab or lab in arrays:
            return
        param_io.refuse_per_trial_read(net, lab, "An observation")
        vec = _resolve(lab)
        if vec is None:
            raise ValueError(
                f"An observation references network.{lab} but it cannot be built from the network: "
                f"'positions' needs node positions, 'instrength' needs Network.matrix('weight'), and a "
                f"named per-node attribute needs either that node parameter or a nodes/{lab} dataset in the companion file."
            )
        arrays[lab] = vec.tolist()

    for ref in _network_const_refs(experiment, observer_params=True):
        add(ref)
    return arrays


def used_const(ref: Any) -> str:
    """Module-constant identifier holding the array a pipeline argument's ``used:`` reference *ref* reads: its ``output`` and a digest of the whole reference, so arguments that read one array share a constant and arguments that read two never do."""
    import json
    import zlib

    output = re.sub(r"\W", "_", str(slot_of(ref, "output")))
    digest = zlib.crc32(json.dumps(ref.model_dump(mode="json", exclude_none=True), sort_keys=True).encode())
    return f"_used_{output}_{digest:08x}"


def collect_used_argument_arrays(experiment: Any) -> dict[str, list]:
    """Embed the arrays pipeline-step arguments read through ``used:`` as ``{constant: nested list}``, keyed by :func:`used_const`.

    Each reference is resolved when the code is generated, through :func:`tvbo.specify.sources.dataref.resolve_dataref` with what the experiment's references resolve against, and the script carries the array as a module constant, as it carries a connectome matrix, so neither a run nor a kit's frozen script reads the network file or the database. A reference to another run's or an analysis's output, a cohort or a file has been read into the argument's ``value`` before the code is generated (:meth:`SimulationExperiment.arguments_bound`), so what reaches here names a network's array: its ``iri`` names a network, or it names no WHERE and its ``output`` is ``network.<name>``, this experiment's own network (:func:`tvbo.specify.sources.dataref.network_reference_array`). Any other local reference names an output of this run and raises, naming the observation, the step and the argument.
    """
    import numpy as np

    from tvbo.specify.sources import dataref

    context = experiment._reference_context() if hasattr(experiment, "_reference_context") else {}
    arrays: dict[str, list] = {}
    for obs_name, obs in keyed_items(slot_of(experiment, "observations", None), "observations"):
        for index, step in enumerate(as_list(slot_of(obs, "pipeline", None))):
            for arg_name, arg in keyed_items(slot_of(step, "arguments", None), "arguments"):
                ref = slot_of(arg, "used")
                if ref is None or used_const(ref) in arrays:
                    continue
                where = f"Observation {obs_name!r}, pipeline step {pipeline_step_name(step, index)!r}: argument {arg_name!r}"
                values = dataref.network_reference_array(ref, slot_of(experiment, "network", None), where, **context)
                if values is None:
                    raise ValueError(
                        f"{where} reads data with `used:` that is not a network's array. A reference that names no experiment, analysis, cohort or `iri` is an output of this run, which a pipeline argument binds with `value: <observation>`, unless its `output` is `network.<name>`, an array of this experiment's own network."
                    )
                arrays[used_const(ref)] = np.asarray(values.values).tolist()
    return arrays
