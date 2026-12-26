# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2


"""A model or a network as a PyRates circuit.

A circuit is PyRates' own YAML: an `OperatorTemplate` per model (`operator_template`), a node per population and the `CircuitTemplate` that joins them (`circuit_of`). `circuit_yaml` writes the circuit of an experiment, and `tvbo.generate.backends.pyrates.reader` reads operators back as models.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from tvbo.generate.backends.base import refuse_declared_delays
from tvbo.specify.elaboration.connections import connections_delayed, dense_matrix, edge_param, network_couplings
from tvbo.specify.elaboration.nodes import dynamics_library, node_dynamics_name
from tvbo.specify.elaboration.values import run_seed
from tvbo.specify.methods.network.edges import _holds_tract
from tvbo.specify.methods.network.nodes import _label_or_id

if TYPE_CHECKING:
    from tvbo.specify.datamodel import Dynamics

COUPLING_SENT, COUPLING_SUM = "coupling_sent", "summed"
"""The variables a coupling function's edges read at the sending node and add onto at the receiving one (`coupled_model`). The second is shorter than PyRates's own ``target_idx``, also with the place `_placed` adds: PyRates orders its vectorized equations by the shortest name in an indexed left-hand side, so a longer one is read before the edges have written it wherever a node receives no connection."""

CLOCK = "clock"
"""The input an operator reads the time from: PyRates' own ``t`` counts evaluations under a fixed step (`tvbo.generate.backends.pyrates.adapter.PyRatesAdapter`), so whoever runs the circuit feeds it the time."""

PYRATES_REPL = {
    "I": "I_",
    "gamma": "gamma_",
    "beta": "beta_",
    "zeta": "zeta_",
    "lambda": "lambda_",
    "E": "E_",
    "N": "N_",
    "S": "S_",
    "O": "O_",
    "Q": "Q_",
    "epsilon": "epsilon_",
    "y": "y_",
    "dy": "dy_",
}

_PYRATES_REPL_REVERSE = {safe: original for original, safe in PYRATES_REPL.items()}
"""PyRates-safe name back to the original TVBO name, derived so the two cannot drift."""


def pyrates_names(model, fortran: bool = False) -> dict[str, str]:
    """The name PyRates declares each symbol under: `PYRATES_REPL`'s, and with *fortran* the one `fortran_names` gives it besides.

    PyRates reserves the names `PYRATES_REPL` suffixes. Its Fortran backend, which the AUTO-07p continuation compiles, is case-insensitive too, so with *fortran* the symbols of *model* whose PyRates names differ only in case are renamed apart (``A`` keeps its name, ``a`` becomes ``alow``), and the map covers every symbol *model* declares as well as every name `PYRATES_REPL` does.
    """
    if not fortran:
        return PYRATES_REPL
    from tvbo.generate.backends.auto7p.adapter import fortran_names

    symbols = [
        *(model.derived_variables or {}),
        *(model.state_variables or {}),
        *(model.parameters or {}),
        *(model.derived_parameters or {}),
        *(getattr(model, "coupling_inputs", None) or {}),
    ]
    safe = {key: PYRATES_REPL.get(key, key) for key in symbols}
    fortran_safe = fortran_names(safe.values())
    return {**PYRATES_REPL, **{key: fortran_safe[name] for key, name in safe.items()}}


def circuit_label(label) -> str:
    """The name a node or a circuit labelled *label* has in a PyRates circuit: each character that is neither part of a word nor a dot becomes an underscore, so the label can neither end the YAML key it is written as nor split the ``node/operator/variable`` path that addresses it."""
    return re.sub(r"[^\w.]", "_", str(label))


def refuse_shared_circuit_labels(network) -> None:
    """Raise where two nodes of *network* carry different labels that `circuit_label` spells alike: a circuit keys its nodes by that name, so one node would take the place of the other."""
    spelled: dict[str, str] = {}
    for label in (str(node.label) for node in getattr(network, "nodes", None) or [] if getattr(node, "label", None)):
        first = spelled.setdefault(circuit_label(label), label)
        if first != label:
            raise ValueError(
                f"nodes {first!r} and {label!r} are both named {circuit_label(label)!r} in a PyRates circuit, which keeps letters, digits, underscores and dots of a label; give one a label that differs in those."
            )


def tvbo_name(name: str) -> str:
    """The name tvbo gives what PyRates calls *name*, `PYRATES_REPL` read backwards."""
    return _PYRATES_REPL_REVERSE.get(name, name)


def _holds(condition):
    """*condition*, a comparison or a logical combination of comparisons, as an expression in functions PyRates has that is one where it holds and zero elsewhere, at equality too.

    A side that is a sum stands inside a function of its own, ``maxi(side, side)``, so that it is summed before the sides are compared, as the condition states it.

    Raises:
        NotImplementedError: *condition* holds something else.
    """
    import sympy

    sign, maxi = sympy.Function("sign"), sympy.Function("maxi")

    def compared(left, right):
        left, right = (maxi(side, side) if side.is_Add else side for side in (left, right))
        return sign(left - right)

    def reaches(left, right, at_equality):
        return 0.5 + 0.5 * sign(compared(left, right) + (0.5 if at_equality else -0.5))

    if condition in (sympy.true, sympy.false):
        return sympy.Integer(condition == sympy.true)
    if isinstance(condition, sympy.And):
        return sympy.Mul(*map(_holds, condition.args))
    if isinstance(condition, sympy.Or):
        return 1 - sympy.Mul(*(1 - _holds(part) for part in condition.args))
    if isinstance(condition, sympy.Not):
        return 1 - _holds(condition.args[0])
    if isinstance(condition, (sympy.Ge, sympy.Gt)):
        return reaches(condition.lhs, condition.rhs, isinstance(condition, sympy.Ge))
    if isinstance(condition, (sympy.Le, sympy.Lt)):
        return reaches(condition.rhs, condition.lhs, isinstance(condition, sympy.Le))
    if isinstance(condition, (sympy.Eq, sympy.Ne)):
        equal = 1 - compared(condition.lhs, condition.rhs) ** 2
        return equal if isinstance(condition, sympy.Eq) else 1 - equal
    raise NotImplementedError(f"the pyrates backend evaluates no condition of the form `{condition}`.")


def _convert_piecewise(pw):
    """*pw*, a ``Piecewise``, as the arithmetic PyRates evaluates: each branch times whether its condition holds (`_holds`), plus the rest times whether it does not, from the last branch backwards."""
    *branches, (result, _) = pw.args
    for value, condition in reversed(branches):
        holds = _holds(condition)
        result = holds * value + (1 - holds) * result
    return result


def _pyrates_compatible(expr):
    """Rewrite the constructs PyRates cannot evaluate: ``Piecewise``, ``Abs``, ``Mod``."""
    import sympy

    if isinstance(expr, sympy.Piecewise):
        expr = _convert_piecewise(expr)
    if expr.args and (converted := [_pyrates_compatible(part) for part in expr.args]) != list(expr.args):
        expr = expr.func(*converted)
    expr = expr.replace(
        lambda e: isinstance(e, sympy.Abs),
        lambda e: sympy.Function("sign")(e.args[0]) * e.args[0],
    )
    return expr.replace(
        lambda e: isinstance(e, sympy.Mod),
        lambda e: sympy.Function("fmod")(e.args[0], e.args[1]),
    )


def _renamed_scope(model, repl: dict[str, str]) -> dict:
    """The model's own symbols, rebuilt under their PyRates-safe names, those *repl* gives them.

    Equations are sympified against this so a declared name shadows SymPy's globals — without it PinskyRinzelCA3's ``chi`` parses as the hyperbolic cosine integral.

    The rebuild is what makes renaming survive the round trip. Binding the safe name to the *original* symbol makes ``sympify("gamma_")`` return ``Symbol("gamma")``, which prints back as ``gamma`` and undoes the rename — the equation then said ``gamma*x`` while the variable block declared ``gamma_``, and PyRates resolved the orphaned ``gamma`` to SymPy's gamma function.
    """
    import sympy

    scope = {}
    for key, symbol in model.get_symbolic_elements().items():
        safe = repl.get(key, key)
        if safe == key:
            scope[key] = symbol
        elif isinstance(symbol, sympy.Symbol):
            scope[safe] = sympy.Symbol(safe)
        else:
            scope[safe] = sympy.Function(safe)
    return scope


def _opening(model, seed: int | None, instances: int) -> dict[str, float]:
    """The state every node of *model* opens on: the draw of *seed* (`baked_opening`), or each variable's initial value where it is None."""
    from tvbo.specify.elaboration.starts import baked_opening
    from tvbo.specify.elaboration.values import initial_value

    if seed is None:
        return {name: initial_value(variable) for name, variable in (model.state_variables or {}).items()}
    return baked_opening(model, seed, "pyrates", instances)


def operator_template(
    model,
    op_name: str | None = None,
    fortran: bool = False,
    seed: int | None = 0,
    instances: int = 1,
) -> dict:
    """Resolve a Dynamics model into the fields of a PyRates ``OperatorTemplate``.

    Everything the template needs to decide is decided here, so the Mako file only emits: names are renamed through `pyrates_names`, functions are inlined (PyRates YAML has no user functions), and unsupported constructs are rewritten by :func:`_pyrates_compatible`.

    Equations are sympified against :func:`_renamed_scope`, keyed by the renamed spelling because renaming has already been applied to the equation strings.

    Args:
        model: The :class:`~tvbo.specify.datamodel.Dynamics` to convert.
        op_name: Operator name; defaults to ``<model name>_op``.
        fortran: Whether the operator is compiled by PyRates's Fortran backend, which renames the symbols that differ only in case (`pyrates_names`).
        seed: The run's seed (`run_seed`): each state variable opens at the draw tvb and jax open on (`baked_opening`), and a distribution on an operator more than one node runs is refused. None for a continuation, whose start is each variable's initial value.
        instances: How many nodes run the operator.

    Returns:
        dict: ``op_name``, ``description``, ``equations`` (list of strings) and ``variables`` (name → PyRates spec).
    """
    from tvbo.generate.printing.reserved import refuse_declared_names
    from tvbo.specify.elaboration.values import parameter_number
    from tvbo.specify.equations.dependencies import time_dependent_equations
    from tvbo.specify.equations.text import sympify as tvbo_sympify

    repl = pyrates_names(model, fortran)
    if time_dependent_equations(model):
        repl = {**repl, "t": CLOCK}
    name = model.name or "tvbo_model"
    scope = _renamed_scope(model, repl)

    def compat(eq_str):
        return str(_pyrates_compatible(tvbo_sympify(eq_str, locals=scope)))

    # `local_coupling` is a TVB-ism; drop it unless this model actually declares it.
    coupling = list((getattr(model, "coupling_inputs", None) or {}).keys())
    remove = [] if "local_coupling" in coupling else ["local_coupling"]

    def render(obj):
        return model.render_equation(obj, format="sympy", inline_functions=True, replace=repl, remove=remove)

    equations: list[str] = []
    variables: dict[str, object] = {}
    opening = _opening(model, seed, instances)

    for key, dv in (model.derived_variables or {}).items():
        display = repl.get(key, key)
        equations.append(f"{display} = {compat(render(dv))}")
        variables[display] = "variable"
    variables |= {key: f"variable({value})" for key, value in sent_openings(model, opening).items()}

    for key, sv in (model.state_variables or {}).items():
        display = repl.get(key, key)
        equations.append(f"{display}' = {compat(render(sv))}")
        variables[display] = f"variable({opening[key]})"

    if "t" in repl:
        refuse_declared_names([model], {CLOCK}, "the input PyRates reads the time from")
        variables[CLOCK] = "input"

    for key, param in (model.parameters or {}).items():
        variables[repl.get(key, key)] = parameter_number(param.value)

    for key, dp in (model.derived_parameters or {}).items():
        display = repl.get(key, key)
        equations.append(f"{display} = {render(dp)}")
        variables[display] = "variable"

    for key in getattr(model, "coupling_inputs", None) or {}:
        variables[repl.get(key, key)] = "input"

    described = " ".join((model.description or f"TVBO model: {name}").split())
    description = "".join(filter(str.isprintable, described)).replace("\\", "\\\\").replace('"', "'")
    return {
        "op_name": op_name or f"{name}_op",
        "description": description,
        "equations": equations,
        "variables": variables,
    }


def sent_openings(model, opening: dict[str, float]) -> dict[str, float]:
    """What each variable *model* sends down its edges (`COUPLING_SENT`) is worth in the state *opening*, by its name: the value a delayed edge brings until its delay has passed."""
    from sympy import Symbol

    from tvbo.specify.equations.expression import parse_eq

    scope = model.get_symbolic_elements()
    state = {Symbol(name): value for name, value in opening.items()}
    return {
        name: float(parse_eq(variable.equation, local_dict=scope).subs(state))
        for name, variable in model.derived_variables.items()
        if name.startswith(COUPLING_SENT)
    }


def node_values(model, network, seed: int | None, instances: int) -> list[dict[str, float]]:
    """What each node of *network* states for itself over the operator of *model*, one dictionary per node in declaration order, keyed as PyRates names the variables: the parameters and the initial state it declares (`node_parameter_arrays`, `node_initial_states`), and what it sends down its edges in that state (`sent_openings`)."""
    from tvbo.specify.elaboration.nodes import node_initial_states, node_parameter_arrays

    shared = np.array([*_opening(model, seed, instances).values()])
    openings = node_initial_states(network, model, np.tile(shared[:, None], len(network.nodes)))
    parameters = node_parameter_arrays(network, model)
    operator, _ = network_operator(model, network)
    stated = []
    for row in range(len(network.nodes)):
        own = {name: values[row] for name, values in parameters.items() if values[row] != model.parameters[name].value}
        if (openings[:, row] != shared).any():
            opening = dict(zip(model.state_variables, openings[:, row], strict=True))
            own |= opening | sent_openings(operator, opening)
        stated.append({PYRATES_REPL.get(name, name): float(value) for name, value in own.items()})
    return stated


def edge_channel(model) -> tuple[dict[int, str], dict[int, str]]:
    """The variable a node of *model* sends and the one it receives on, each under the place 0 (`joined`), where no coupling function is declared: its first output, else its first state, and its first coupling input, else the same variable. Named as the operator names them."""
    sources = [str(name) for name in [*(model.output or []), *(model.state_variables or {})]] or ["x"]
    targets = [str(name) for name in getattr(model, "coupling_inputs", None) or {}] or sources
    return {0: PYRATES_REPL.get(sources[0], sources[0])}, {0: PYRATES_REPL.get(targets[0], targets[0])}


def joined(sent: dict[int, str], received: dict[int, str]) -> list[tuple[str, str]]:
    """The ``(source variable, target variable)`` pairs a connection joins, one edge each: what the sending node writes under a place among its `sent_states` to what the receiving node sums under the same place; none where either end has nothing to join.

    Raises:
        NotImplementedError: The receiving node reads a place the sending node does not send.
    """
    if not sent or not received:
        return []
    unsent = sorted(received.keys() - sent.keys())
    if unsent:
        raise NotImplementedError(
            f"a node reads the sending node's transmitted states number {', '.join(map(str, unsent))} (from 0), and the sending node's operator sends only {', '.join(map(str, sent))}. Run the network on tvb, tvboptim, jax or the python backend."
        )
    return [(sent[place], variable) for place, variable in received.items()]


def coupling_reads(model, network) -> dict[str, str]:
    """The state each global coupling input of *model* that the coupling function of *network* writes reads at the sending node, by the wiring every backend shares (`tvbo.specify.elaboration.coupling.accumulated_states`): an input another input's name or ``source`` leaves without a coupling receives none."""
    from tvbo.specify.elaboration.coupling import accumulated_states

    return accumulated_states(model, network_couplings(network))


def coupled_model(model, coupling, reads):
    """*model* with *coupling* written into its operator, and the variables its connections join.

    A PyRates edge multiplies one source variable by a weight and adds it onto one target variable, so for each state the inputs read the pre-expression becomes a variable the node sends (`COUPLING_SENT`), its edges sum it onto `COUPLING_SUM`, and each input is the post-expression of that sum plus its own `driven_input`. *reads* gives the state each written input reads (`coupling_reads`), which ``x_j`` stands for; a model without inputs sends the first of its `sent_states`. The variables of the state at place ``k`` among the `sent_states` end in ``_k``, except the first. The coupling's parameters are written as their values.

    Returns:
        tuple: the coupled copy of *model*, and the variables it sends and those it receives on, by the place of the state they carry (`joined`).

    Raises:
        NotImplementedError: an expression reads something the edge does not carry, such as the target's own state (``x_i``), or a parameter holds one value per node.
        ValueError: *model* declares a name one of these variables has (`tvbo.generate.printing.reserved.refuse_declared_names`).
    """
    from tvbo.generate.printing.reserved import refuse_declared_names
    from tvbo.specify import datamodel as dm
    from tvbo.specify.elaboration.coupling import sent_states
    from tvbo.specify.elaboration.values import is_array_valued, parameter_number
    from tvbo.specify.equations.text import sympify

    states = sent_states(model, coupling)
    if not reads and not states:
        return model, ({}, {})
    parameters = {str(name): p.value for name, p in (coupling.parameters or {}).items() if p.value is not None}
    listed = [name for name, value in parameters.items() if is_array_valued(value)]
    if listed:
        raise NotImplementedError(
            f"coupling {coupling.name} gives {', '.join(listed)} one value per node, and the pyrates backend writes a coupling's parameters as single numbers."
        )
    transmitted = {
        **{f"x_j[{k}]": name for k, name in enumerate(states)},
        **{f"{name}_j": name for name in states},
        **{name: name for name in states},
    }

    def written(expression, names):
        """*expression* with every name replaced through *names* and each parameter by its value."""
        names = {**names, **{name: f"({parameter_number(value)})" for name, value in parameters.items()}}
        text = re.sub(r"(?<![\w.])[A-Za-z_]\w*(\[\d+\])?", lambda name: names.get(name[0], name[0]), expression)
        unread = {str(symbol) for symbol in sympify(text, locals=model.get_symbolic_elements()).free_symbols} - {
            *names.values()
        }
        if unread:
            raise NotImplementedError(
                f"coupling {coupling.name}'s expression `{expression}` reads {', '.join(sorted(unread))}, and a PyRates edge carries only the sending node's states ({', '.join(states)}). "
                "Run it on tvb, tvboptim, jax or the python backend."
            )
        return text

    coupling = coupling.fill_post_expression()
    pre, post = coupling.pre_expression, coupling.post_expression
    if any(expression and (expression.conditionals or str(expression.rhs).startswith("[")) for expression in (pre, post)):
        raise NotImplementedError(
            f"coupling {coupling.name} writes an expression in branches or as a list, which the pyrates backend does not lower."
        )
    pre_text = str(pre.rhs) if pre and pre.rhs else "x_j"
    places = {name: states.index(state) for name, state in reads.items()}
    sent = {place: _placed(COUPLING_SENT, place) for place in sorted(set(places.values())) or [0]}
    received = {place: _placed(COUPLING_SUM, place) for place in sorted(set(places.values()))}
    lowered = {
        variable: written(
            pre_text, {**transmitted, **dict.fromkeys(("x_j", "incoming_states", "local_states"), states[place])}
        )
        for place, variable in sent.items()
    }
    for name, place in places.items():
        lowered[name] = f"{written(str(post.rhs), {'gx': received[place]})} + {driven_input(name)}"
    fed = [*received.values(), *map(driven_input, reads)]
    refuse_declared_names([model], {*sent.values(), *fed}, f"a variable of the PyRates circuit that carries {coupling.name}")
    coupled = model.model_copy(deep=True)
    coupled.derived_variables = {
        **{name: dm.DerivedVariable(name=name, equation=dm.Equation(rhs=rhs)) for name, rhs in lowered.items()},
        **(coupled.derived_variables or {}),
    }
    coupled.coupling_inputs = {
        **{name: declared for name, declared in coupled.coupling_inputs.items() if name not in reads},
        **{name: dm.CouplingInput(name=name) for name in fed},
    }
    return coupled, (sent, received)


def _placed(variable: str, place: int) -> str:
    """The name of *variable* for the transmitted state at *place*."""
    return f"{variable}_{place}" if place else variable


def network_operator(model, network) -> tuple[Dynamics, tuple[dict[int, str], dict[int, str]]]:
    """The operator a node of *network* running *model* has, and the variables it sends and receives on (`joined`): *model* with the network's coupling function written in (`coupled_model`), or as it stands with `edge_channel` where the network declares none.

    Raises:
        NotImplementedError: the network declares several couplings, which one weight per connection does not tell apart.
    """
    couplings = network_couplings(network)
    if not couplings:
        return model, edge_channel(model)
    if len(couplings) > 1:
        raise NotImplementedError(
            f"the pyrates backend lowers one coupling function per network, and this one declares {', '.join(couplings)}."
        )
    return coupled_model(model, next(iter(couplings.values())), coupling_reads(model, network))


def driven_input(name: str) -> str:
    """The variable an external signal on the coupling input *name* is fed to where a coupling function writes *name* itself."""
    return f"{name}_driven"


def nodes_by_model(network, models: dict) -> dict[str, dict]:
    """The nodes of *network* that run each model, by its name: its operator, the labels of the nodes in the circuit and their rows in the matrices of the network. A node that names no model runs the first of *models*."""
    placed: dict[str, dict] = {}
    for row, node in enumerate(network.nodes):
        name = node_dynamics_name(node, next(iter(models)))
        own = placed.setdefault(name, {"op": f"{name}_op", "nodes": [], "rows": []})
        own["nodes"].append(circuit_label(_label_or_id(node.label, node.id)))
        own["rows"].append(row)
    return placed


def _connections(network, time_unit: str | None) -> list[tuple[int, int, float, float]]:
    """Each connection of *network* as its source and target row, its weight and the delay it is integrated with: the edges it places, an undirected one in both directions under a coupling function, else the entries of its weight matrix.

    Raises:
        NotImplementedError: *network* declares its delays (`refuse_declared_delays`).
    """
    delayed = connections_delayed(network)
    refuse_declared_delays(network, "pyrates-yaml", delayed=delayed)
    placed = network._placed_edges()
    weights = None if placed else dense_matrix(network, "weight")
    delays = np.zeros((len(network.nodes),) * 2)
    if delayed and (network.states_delays() or _holds_tract(network.lengths_matrix)):
        delays = np.nan_to_num(network.calculate_delays(output_unit=time_unit))
    if weights is not None:
        return [(j, i, float(weights[i, j]), float(delays[i, j])) for i, j in np.argwhere(np.asarray(weights) != 0)]
    row = {node.id: k for k, node in enumerate(network.nodes)}
    listed = {(edge.source, edge.target) for edge in placed}
    coupled = bool(network_couplings(network))
    connections = []
    for edge in placed:
        source, target, weight = row[edge.source], row[edge.target], float(edge_param(edge, "weight", 1.0))
        connections.append((source, target, weight, float(delays[target, source])))
        if coupled and not edge.directed and (edge.target, edge.source) not in listed:
            connections.append((target, source, weight, float(delays[target, source])))
    return connections


def circuit_of(models: dict, network=None, fortran: bool = False, seed: int | None = 0, edges: bool = True, time_unit=None):
    """The PyRates YAML of *models* on the nodes of *network*, complete to be run: an operator and a node template per model, and the circuit that joins the nodes. It is named after the network, else after the model of its single node.

    Args:
        models: The models by name, the first of which runs on every node that names none.
        network: The network, one node when None.
        fortran: Whether PyRates's Fortran backend compiles it, which the AUTO-07p continuation uses; the operators then rename the symbols that differ only in case (`pyrates_names`).
        seed: The seed of the run, on which each operator opens at the draw tvb and jax open on (`operator_template`); None for a continuation, which starts from each variable's initial value.
        edges: Whether the connections are written. A caller that joins the nodes itself passes False.
        time_unit: The clock the circuit is integrated on, the network's own time unit when None; the delays are written on it.

    Raises:
        ValueError: *models* is empty.
    """
    from tvbo.generate import templates
    from tvbo.specify.datamodel import Network

    network = network or Network(number_of_nodes=1)
    refuse_shared_circuit_labels(network)
    connections = _connections(network, time_unit) if edges else []
    if not models:
        raise ValueError(
            "this network names no model for its nodes, and a PyRates circuit runs one on each; render the experiment that runs it."
        )
    placed = nodes_by_model(network, models)
    nodes, operators, channels = {}, [], {}
    for name, own in placed.items():
        model, instances = models[name], len(own["nodes"])
        operator, sent_and_received = network_operator(model, network)
        operators.append(operator_template(operator, own["op"], fortran=fortran, seed=seed, instances=instances))
        stated = node_values(model, network, seed, instances)
        for label, row in zip(own["nodes"], own["rows"], strict=True):
            nodes[row] = {"label": label, "model": name, "op": own["op"], "values": stated[row]}
            channels[row] = sent_and_received
    joins = [
        (
            f"{nodes[source]['label']}/{nodes[source]['op']}/{sent}",
            f"{nodes[target]['label']}/{nodes[target]['op']}/{received}",
            weight,
            delay,
        )
        for source, target, weight, delay in connections
        for sent, received in joined(channels[source][0], channels[target][1])
    ]
    alone = f"{next(iter(placed))}_circuit" if len(nodes) == 1 else "tvbo_circuit"
    return templates.lookup.get_template("tvbo-pyrates-experiment.yaml.mako").render(
        circuit=circuit_label(network.label or alone),
        operators=operators,
        nodes=[nodes[row] for row in sorted(nodes)],
        joins=joins,
    )


def circuit_yaml(experiment, edges: bool = True) -> str:
    """The circuit of the elaborated *experiment*, its stimuli written into the models, on the draw of its seed and on its clock (`circuit_of`)."""
    from tvbo.specify.elaboration.stimuli import write_out_stimuli

    experiment = write_out_stimuli(experiment)
    return circuit_of(
        dynamics_library(experiment), experiment.network, seed=run_seed(experiment), edges=edges, time_unit=experiment._clock()
    )
