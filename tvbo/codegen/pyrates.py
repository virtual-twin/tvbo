# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2


"""PyRates Integration Module.

Provides modular conversion between TVBO Dynamics/Network models and PyRates YAML format.

PyRates uses a YAML-based template system with:
- OperatorTemplate: Contains equations and variables (dynamics)
- NodeTemplate: Contains one or more operators (node)
- EdgeTemplate: Defines edge operators (coupling)
- CircuitTemplate: Contains nodes and edges (network)

TVBO Templates (modular):
- tvbo-pyrates-model.yaml.mako: OperatorTemplate only (dynamics)
- tvbo-pyrates-network.yaml.mako: NodeTemplate + CircuitTemplate (topology)
- tvbo-pyrates-experiment.yaml.mako: Complete runnable YAML (model + network)

Example:
-------
>>> from tvbo import Dynamics
>>> model = Dynamics(name="JansenRitModel")
>>>
>>> # Export model only (OperatorTemplate)
>>> operator_yaml = to_pyrates_model_yaml(model)
>>>
>>> # Export network only (Node + Circuit)
>>> network_yaml = to_pyrates_network_yaml(model)
>>>
>>> # Export complete experiment (ready to run)
>>> experiment_yaml = model.to_yaml(format="pyrates")
>>> model.to_yaml(format="pyrates", filepath="mymodel.yaml")
>>>
>>> # Load a PyRates model
>>> model = Dynamics.from_pyrates("mymodel.yaml")
>>>
>>> # Export a Network (circuit) to PyRates
>>> from tvbo.classes.network import Network
>>> network = Network(connectome)
>>> network.to_yaml(format="pyrates", filepath="circuit.yaml")

References:
----------
- PyRates documentation: https://pyrates.readthedocs.io/
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tvbo.classes.dynamics import Dynamics
    from tvbo.classes.network import Network

COUPLING_SENT, COUPLING_SUM = "coupling_sent", "summed"
"""The variables a coupling function's edges read at the sending node and add onto at the receiving one (`coupled_model`). The second is shorter than PyRates's own ``target_idx``, also with the place `_placed` adds: PyRates orders its vectorized equations by the shortest name in an indexed left-hand side, so a longer one is read before the edges have written it wherever a node receives no connection."""

CLOCK = "clock"
"""The input an operator reads the time from: PyRates' own ``t`` counts evaluations under a fixed step (`tvbo.adapters.pyrates.PyRatesAdapter`), so whoever runs the circuit feeds it the time."""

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
    """The name PyRates declares each symbol under: `PYRATES_REPL`'s, and with *fortran* the one `ContinuationAdapter.fortran_names` gives it besides.

    PyRates reserves the names `PYRATES_REPL` suffixes. Its Fortran backend, which the AUTO-07p continuation compiles, is case-insensitive too, so with *fortran* the symbols of *model* whose PyRates names differ only in case are renamed apart (``A`` keeps its name, ``a`` becomes ``alow``), and the map covers every symbol *model* declares as well as every name `PYRATES_REPL` does.
    """
    if not fortran:
        return PYRATES_REPL
    from tvbo.adapters.base import ContinuationAdapter

    symbols = [
        *(model.derived_variables or {}),
        *(model.state_variables or {}),
        *(model.parameters or {}),
        *(model.derived_parameters or {}),
        *(getattr(model, "coupling_inputs", None) or {}),
    ]
    safe = {key: PYRATES_REPL.get(key, key) for key in symbols}
    fortran_safe = ContinuationAdapter.fortran_names(safe.values())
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


def _unrename_pyrates(name: str) -> str:
    """Reverse PYRATES_REPL: restore original TVBO name from PyRates-safe name."""
    return _PYRATES_REPL_REVERSE.get(name, name)


def _unrename_expr(expr_str: str) -> str:
    """Reverse PYRATES_REPL in an expression string (whole-word replacement)."""
    for pyrates_name, orig_name in _PYRATES_REPL_REVERSE.items():
        # Word-boundary replacement to avoid partial matches
        expr_str = re.sub(r"\b" + re.escape(pyrates_name) + r"\b", orig_name, expr_str)
    return expr_str


def _extract_sign_arg(cond):
    """Argument of ``sign`` for a relational, plus whether the sign must be flipped.

    Returns ``(arg, negate)`` such that ``sign(arg)`` is positive exactly when *cond* holds, or ``(None, False)`` when *cond* is not a form this can express.
    """
    import sympy

    if isinstance(cond, (sympy.StrictGreaterThan, sympy.GreaterThan)):
        return cond.lhs - cond.rhs, False
    if isinstance(cond, (sympy.StrictLessThan, sympy.LessThan)):
        return cond.lhs - cond.rhs, True
    return None, False


def _convert_piecewise(pw):
    """Rewrite a ``Piecewise`` as sign arithmetic, which PyRates can evaluate.

    ``Piecewise((a, x > c), (b, True))`` becomes ``(a + b)/2 + (a - b)/2 * sign(x - c)``; a ``<`` comparison flips the sign term.
    Extra branches nest from the last backwards. A branch whose condition is not a simple relational cannot be expressed this way, and the original is returned untouched so the failure surfaces in PyRates rather than as a silent misread.
    """
    import sympy

    pieces = list(pw.args)
    result = pieces[-1][0]
    for val, cond in reversed(pieces[:-1]):
        sign_arg, negate = _extract_sign_arg(cond)
        if sign_arg is None:
            return pw
        s = sympy.Function("sign")(sign_arg)
        if negate:
            s = -s
        result = (val + result) / 2 + (val - result) / 2 * s
    return result


def _pyrates_compatible(expr):
    """Rewrite the constructs PyRates cannot evaluate: ``Piecewise``, ``Abs``, ``Mod``."""
    import sympy

    if expr.args:
        new_args = [_pyrates_compatible(a) for a in expr.args]
        if new_args != list(expr.args):
            expr = expr.func(*new_args)
    if isinstance(expr, sympy.Piecewise):
        expr = _convert_piecewise(expr)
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


def operator_template(
    model,
    op_name: str | None = None,
    fortran: bool = False,
    seed: int | None = 0,
    stimulated: Sequence[str] = (),
    instances: int = 1,
) -> dict:
    """Resolve a Dynamics model into the fields of a PyRates ``OperatorTemplate``.

    Everything the template needs to decide is decided here, so the Mako file only emits: names are renamed through `pyrates_names`, functions are inlined (PyRates YAML has no user functions), and unsupported constructs are rewritten by :func:`_pyrates_compatible`.

    Equations are sympified against :func:`_renamed_scope`, keyed by the renamed spelling because renaming has already been applied to the equation strings.

    Args:
        model: The :class:`~tvbo.classes.dynamics.Dynamics` to convert.
        op_name: Operator name; defaults to ``<model name>_op``.
        fortran: Whether the operator is compiled by PyRates's Fortran backend, which renames the symbols that differ only in case (`pyrates_names`).
        seed: The run's seed (`run_seed`): each state variable opens at the draw tvb and jax open on (`baked_opening`), and a distribution on an operator more than one node runs is refused. None for a continuation, whose start is each variable's initial value.
        stimulated: The variables the experiment's stimuli drive. A stimulus on a state variable adds to its derivative, through its `driven_input`; one on a name the model reads and does not declare is that input.
        instances: How many nodes run the operator.

    Returns:
        dict: ``op_name``, ``description``, ``equations`` (list of strings) and ``variables`` (name → PyRates spec).
    """
    from tvbo.adapters.base import baked_opening
    from tvbo.classes.equation import sympify as tvbo_sympify
    from tvbo.codegen.code import refuse_declared_names
    from tvbo.codegen.templater import time_dependent_equations
    from tvbo.templates.base.utils import referenced
    from tvbo.utils import initial_value, parameter_number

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
    if seed is None:
        opening = {key: initial_value(sv) for key, sv in (model.state_variables or {}).items()}
    else:
        opening = baked_opening(model, seed, "pyrates", instances)

    for key, dv in (model.derived_variables or {}).items():
        display = repl.get(key, key)
        equations.append(f"{display} = {compat(render(dv))}")
        variables[display] = "variable"
    variables |= {key: f"variable({value})" for key, value in sent_openings(model, opening).items()}

    for key, sv in (model.state_variables or {}).items():
        display = repl.get(key, key)
        added = f" + {driven_input(key)}" if key in stimulated else ""
        equations.append(f"{display}' = {compat(render(sv))}{added}")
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
    for key in stimulated:
        if key in model.state_variables:
            refuse_declared_names([model], {driven_input(key)}, f"the input of the stimulus on {key}")
            variables[driven_input(key)] = "input"
        elif referenced([repl.get(key, key)], *equations):
            variables.setdefault(repl.get(key, key), "input")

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

    from tvbo.parse.expression import parse_eq

    scope = model.get_symbolic_elements()
    state = {Symbol(name): value for name, value in opening.items()}
    return {
        name: float(parse_eq(variable.equation, local_dict=scope).subs(state))
        for name, variable in model.derived_variables.items()
        if name.startswith(COUPLING_SENT)
    }


def node_values(model, network, seed: int, instances: int) -> list[dict[str, float]]:
    """What each node of *network* states for itself over the operator of *model*, one dictionary per node in declaration order, keyed as PyRates names the variables: the parameters and the initial state it declares (`node_parameter_arrays`, `node_initial_states`), and what it sends down its edges in that state (`sent_openings`)."""
    from tvbo.adapters.base import baked_opening, node_initial_states, node_parameter_arrays

    shared = np.array([*baked_opening(model, seed, "pyrates", instances).values()])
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
    """The state each global coupling input of *model* that the coupling function of *network* writes reads at the sending node, by the wiring every backend shares (`tvbo.semantics.coupling.accumulated_states`): an input another input's name or ``source`` leaves without a coupling receives none."""
    from tvbo.semantics.coupling import accumulated_states
    from tvbo.utils import network_couplings

    return accumulated_states(model, network_couplings(network))


def coupled_model(model, coupling, reads):
    """*model* with *coupling* written into its operator, and the variables its connections join.

    A PyRates edge multiplies one source variable by a weight and adds it onto one target variable, so for each state the inputs read the pre-expression becomes a variable the node sends (`COUPLING_SENT`), its edges sum it onto `COUPLING_SUM`, and each input is the post-expression of that sum plus its own `driven_input`. *reads* gives the state each written input reads (`coupling_reads`), which ``x_j`` stands for; a model without inputs sends the first of its `sent_states`. The variables of the state at place ``k`` among the `sent_states` end in ``_k``, except the first. The coupling's parameters are written as their values.

    Returns:
        tuple: the coupled copy of *model*, and the variables it sends and those it receives on, by the place of the state they carry (`joined`).

    Raises:
        NotImplementedError: an expression reads something the edge does not carry, such as the target's own state (``x_i``), or a parameter holds one value per node.
        ValueError: *model* declares a name one of these variables has (`tvbo.codegen.code.refuse_declared_names`).
    """
    from tvbo import datamodel as dm
    from tvbo.classes.equation import sympify
    from tvbo.codegen.code import refuse_declared_names
    from tvbo.semantics.coupling import sent_states
    from tvbo.utils import is_array_valued, parameter_number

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
    from tvbo.utils import network_couplings

    couplings = network_couplings(network)
    if not couplings:
        return model, edge_channel(model)
    if len(couplings) > 1:
        raise NotImplementedError(
            f"the pyrates backend lowers one coupling function per network, and this one declares {', '.join(couplings)}."
        )
    return coupled_model(model, next(iter(couplings.values())), coupling_reads(model, network))


def driven_input(name: str) -> str:
    """The variable an external signal on *name* is fed to where the model writes *name* itself: a coupling input a coupling function writes, or a state variable, whose derivative the signal adds to."""
    return f"{name}_driven"


def to_pyrates_model_yaml(dynamics: Dynamics, filepath: str | None = None) -> str:
    """Export a Dynamics model to PyRates OperatorTemplate YAML (model only).

    This generates ONLY the OperatorTemplate (dynamics/equations).
    Use to_pyrates_network_yaml for topology, or to_pyrates_yaml_string for complete.

    Parameters
    ----------
    dynamics : Dynamics
        TVBO Dynamics model to export.
    filepath : str, optional
        Path to write the YAML file. If None, returns the YAML string.

    Returns:
    -------
    str
        YAML string (or filepath if written to file).
    """
    from tvbo import templates

    template = templates.lookup.get_template("tvbo-pyrates-model.yaml.mako")
    yaml_str = str(template.render(model=dynamics))

    if filepath:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(yaml_str)
        return filepath

    return yaml_str


def to_pyrates_network_yaml(
    dynamics: Dynamics | None = None,
    network: Network | None = None,
    filepath: str | None = None,
) -> str:
    """Export to PyRates NodeTemplate + CircuitTemplate YAML (network topology only).

    This generates ONLY the network structure (nodes, edges, circuit).
    Operators are referenced but not defined.

    Parameters
    ----------
    dynamics : Dynamics, optional
        TVBO Dynamics model for single-node circuit.
    network : Network, optional
        TVBO Network for multi-node circuit.
    filepath : str, optional
        Path to write the YAML file. If None, returns the YAML string.

    Returns:
    -------
    str
        YAML string (or filepath if written to file).
    """
    from tvbo import templates
    from tvbo.adapters.base import refuse_declared_delays

    refuse_shared_circuit_labels(network)
    refuse_declared_delays(network, "pyrates-yaml", delayed=True)
    template = templates.lookup.get_template("tvbo-pyrates-network.yaml.mako")
    yaml_str = str(template.render(model=dynamics, network=network))

    if filepath:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(yaml_str)
        return filepath

    return yaml_str


def to_pyrates_yaml_string(
    dynamics: Dynamics | dict[str, Dynamics] | None = None,
    network: Network | None = None,
    filepath: str | None = None,
    fortran: bool = False,
    seed: int | None = 0,
    stimulated: Sequence[str] = (),
    edges: bool = True,
    time_unit: str | None = None,
) -> str:
    """Export to complete PyRates experiment YAML (model + network, ready to run).

    This generates a self-contained YAML with OperatorTemplate, NodeTemplate, and CircuitTemplate - everything needed to run with PyRates.

    Parameters
    ----------
    dynamics : Dynamics or dict[str, Dynamics], optional
        TVBO Dynamics model for single-node experiment, or a dictionary of dynamics models keyed by name for heterogeneous networks.
    network : Network, optional
        TVBO Network for multi-node experiment.
    filepath : str, optional
        Path to write the YAML file. If None, returns the YAML string.
    fortran : bool, optional
        Whether the YAML is compiled by PyRates's Fortran backend, which the AUTO-07p continuation uses; its operators then rename the symbols that differ only in case (`pyrates_names`).
    seed : int or None, optional
        The run's seed, on which each operator opens at the draw tvb and jax open on (`operator_template`); None for a continuation, which starts from each variable's initial value.
    stimulated : sequence of str, optional
        The variables the experiment's stimuli drive, which the operators take as inputs (`operator_template`).
    edges : bool, optional
        Whether the circuit is run with the edges written here. Under a delayed coupling, or none declared, each carries the delay the network gives it (`Network.calculate_delays`), and a network that declares its delays (`Network.declares_delays`) is refused; a caller that replaces the edges passes False.
    time_unit : str, optional
        The clock the circuit is integrated on, the network's own time unit when None; the delays are written on it.

    Returns:
    -------
    str
        YAML string (or filepath if written to file).
    """
    from tvbo import templates
    from tvbo.adapters.base import dense_matrix, refuse_declared_delays
    from tvbo.behaviour.network import _holds_tract
    from tvbo.utils import connections_delayed

    refuse_shared_circuit_labels(network)
    delayed = connections_delayed(network)
    if edges:
        refuse_declared_delays(network, "pyrates-yaml", delayed=delayed)
    weights = delays = None
    if edges and hasattr(network, "matrix"):
        if not network._placed_edges():
            weights = dense_matrix(network, "weight")
        if delayed and (network.states_delays() or _holds_tract(network.lengths_matrix)):
            delays = np.nan_to_num(network.calculate_delays(output_unit=time_unit))
    template = templates.lookup.get_template("tvbo-pyrates-experiment.yaml.mako")

    heterogeneous = isinstance(dynamics, dict)
    yaml_str = str(
        template.render(
            model=None if heterogeneous else dynamics,
            network=network,
            dynamics=dynamics if heterogeneous else {},
            fortran=fortran,
            seed=seed,
            stimulated=stimulated,
            edges=edges,
            weights=weights,
            delays=delays,
        )
    )

    if filepath:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(yaml_str)
        return filepath

    return yaml_str


# Alias for backward compatibility
def network_to_pyrates_yaml_string(network: Network, filepath: str | None = None) -> str:
    """Export a TVBO Network to complete PyRates experiment YAML.

    Alias for to_pyrates_yaml_string(network=network, filepath=filepath).
    """
    return to_pyrates_yaml_string(network=network, filepath=filepath)


def _pyrates_to_python_expr(expr: str) -> str:
    """Convert PyRates expression syntax to Python/sympy compatible syntax.

    PyRates uses:
    - ^ for exponentiation (Python uses **)
    """
    return expr.replace("^", "**")


def from_pyrates_yaml(filepath: str, operator_key: str | None = None) -> dict:
    """Load a PyRates YAML file and return dict for Dynamics constructor.

    Parameters
    ----------
    filepath : str
        Path to PyRates YAML file.
    operator_key : str, optional
        Name of the specific OperatorTemplate to load (without _op suffix).
        If None, loads the first OperatorTemplate found.

    Returns:
    -------
    dict
        Dictionary suitable for Dynamics(**dict) constructor.

    Raises:
    ------
    ValueError
        If operator_key is specified but not found in the file.
    """
    import yaml

    with open(filepath, encoding="utf-8") as f:
        yaml_data = yaml.safe_load(f)

    # Find all OperatorTemplates
    operators = {}
    for template_name, template_def in yaml_data.items():
        if not isinstance(template_def, dict):
            continue
        if template_def.get("base") == "OperatorTemplate":
            parsed = _parse_single_operator(template_name, template_def)
            operators[parsed["name"]] = parsed

    if not operators:
        raise ValueError(f"No OperatorTemplate found in {filepath}")

    if operator_key is not None:
        if operator_key not in operators:
            available = list(operators.keys())
            raise ValueError(f"Operator '{operator_key}' not found. Available: {available}")
        return operators[operator_key]

    # Return first operator if no key specified
    return next(iter(operators.values()))


def _pyrates_yaml_to_dynamics_dict(yaml_data: dict) -> dict:
    """Parse a PyRates YAML structure into a dict suitable for Dynamics constructor."""
    state_variables = {}
    parameters = {}
    derived_variables = {}
    output = []  # List of variable names (references to state_variables or derived_variables)
    operator_name = None  # Name from OperatorTemplate (preferred)
    node_name = None  # Name from NodeTemplate (fallback)
    description = None

    for template_name, template_def in yaml_data.items():
        if not isinstance(template_def, dict):
            continue

        base = template_def.get("base", "")

        if base == "NodeTemplate":
            # Extract name from NodeTemplate, removing common suffixes
            node_name = template_name
            for suffix in ("_node", "_Node", "Node"):
                if node_name.endswith(suffix):
                    node_name = node_name[: -len(suffix)]
                    break
            continue

        if base != "OperatorTemplate":
            continue

        # Extract name from OperatorTemplate, removing _op suffix
        operator_name = template_name
        for suffix in ("_op", "_Op", "Op"):
            if operator_name.endswith(suffix):
                operator_name = operator_name[: -len(suffix)]
                break

        description = template_def.get("description")

        # Parse equations
        equations = template_def.get("equations", [])
        if isinstance(equations, str):
            equations = [equations]

        variables = template_def.get("variables", {})

        for eq in equations:
            eq = str(eq).strip()

            # Check if differential equation (var' = rhs or d/dt * var = rhs)
            match_prime = re.match(r"(\w+)'\s*=\s*(.+)", eq)
            match_ddt = re.match(r"d/dt\s*\*\s*(\w+)\s*=\s*(.+)", eq)

            if match_prime or match_ddt:
                match = match_prime or match_ddt
                var_name = match.group(1)
                rhs = _pyrates_to_python_expr(match.group(2))

                initial_value = None
                var_spec = variables.get(var_name)
                if isinstance(var_spec, str):
                    # Handle variable(value) syntax
                    if "variable(" in var_spec:
                        iv_match = re.search(r"variable\(([\d.e+-]+)\)", var_spec)
                        if iv_match:
                            initial_value = float(iv_match.group(1))
                    # Handle output(value) syntax - still a state variable with initial value
                    elif "output(" in var_spec:
                        iv_match = re.search(r"output\(([\d.e+-]+)\)", var_spec)
                        if iv_match:
                            initial_value = float(iv_match.group(1))

                state_variables[var_name] = {
                    "name": var_name,
                    "equation": {"lhs": var_name, "rhs": rhs},
                    "initial_value": initial_value,
                }
            else:
                match = re.match(r"(\w+)\s*=\s*(.+)", eq)
                if match:
                    var_name = match.group(1)
                    rhs = _pyrates_to_python_expr(match.group(2))

                    var_spec = variables.get(var_name)
                    # All non-differential equations go to derived_variables
                    derived_variables[var_name] = {
                        "name": var_name,
                        "equation": {"lhs": var_name, "rhs": rhs},
                    }
                    # If marked as output, add name to output list
                    if var_spec == "output" or (isinstance(var_spec, str) and "output(" in var_spec):
                        output.append(var_name)

        for var_name, var_spec in variables.items():
            if var_name in state_variables or var_name in derived_variables or var_name in output:
                continue

            if isinstance(var_spec, (int, float)):
                parameters[var_name] = {
                    "name": var_name,
                    "value": float(var_spec),
                }
            elif isinstance(var_spec, str):
                # Handle input(value) syntax - treat as parameter with default value
                input_match = re.match(r"input\(([\d.e+-]+)\)", var_spec)
                if input_match:
                    parameters[var_name] = {
                        "name": var_name,
                        "value": float(input_match.group(1)),
                    }
                # Skip "output" markers - already handled above

    # Prefer operator name, then node name, then default
    name = operator_name or node_name or "pyrates_model"

    return {
        "name": name,
        "description": description,
        "state_variables": state_variables,
        "parameters": parameters,
        "derived_variables": derived_variables,
        "output": output,
    }


def _parse_single_operator(template_name: str, template_def: dict) -> dict:
    """Parse a single OperatorTemplate into a Dynamics-compatible dict.

    Automatically reverses PYRATES_REPL renames (e.g. ``y_`` -> ``y``, ``gamma_`` -> ``gamma``) so that round-tripped models recover the original TVBO variable names.
    """
    state_variables = {}
    parameters = {}
    derived_variables = {}
    output = []  # List of variable names (references to state_variables or derived_variables)

    # Extract name from OperatorTemplate, removing _op suffix
    name = template_name
    for suffix in ("_op", "_Op", "Op"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break

    description = template_def.get("description")

    # Parse equations
    equations = template_def.get("equations", [])
    if isinstance(equations, str):
        equations = [equations]

    variables = template_def.get("variables", {})

    for eq in equations:
        eq = str(eq).strip()

        # Check if differential equation (var' = rhs or d/dt * var = rhs)
        match_prime = re.match(r"(\w+)'\s*=\s*(.+)", eq)
        match_ddt = re.match(r"d/dt\s*\*\s*(\w+)\s*=\s*(.+)", eq)

        if match_prime or match_ddt:
            match = match_prime or match_ddt
            raw_var = match.group(1)
            raw_rhs = _pyrates_to_python_expr(match.group(2))
            # Reverse PYRATES_REPL renames
            var_name = _unrename_pyrates(raw_var)
            rhs = _unrename_expr(raw_rhs)

            initial_value = None
            var_spec = variables.get(raw_var)  # YAML uses renamed key
            if isinstance(var_spec, str):
                # Handle variable(value) syntax
                if "variable(" in var_spec:
                    iv_match = re.search(r"variable\(([\d.e+-]+)\)", var_spec)
                    if iv_match:
                        initial_value = float(iv_match.group(1))
                # Handle output(value) syntax - still a state variable with initial value
                elif "output(" in var_spec:
                    iv_match = re.search(r"output\(([\d.e+-]+)\)", var_spec)
                    if iv_match:
                        initial_value = float(iv_match.group(1))

            state_variables[var_name] = {
                "name": var_name,
                "equation": {"lhs": var_name, "rhs": rhs},
                "initial_value": initial_value,
            }
        else:
            match = re.match(r"(\w+)\s*=\s*(.+)", eq)
            if match:
                raw_var = match.group(1)
                raw_rhs = _pyrates_to_python_expr(match.group(2))
                var_name = _unrename_pyrates(raw_var)
                rhs = _unrename_expr(raw_rhs)

                var_spec = variables.get(raw_var)
                # All non-differential equations go to derived_variables
                derived_variables[var_name] = {
                    "name": var_name,
                    "equation": {"lhs": var_name, "rhs": rhs},
                }
                # If marked as output, add name to output list
                if var_spec == "output" or (isinstance(var_spec, str) and "output(" in var_spec):
                    output.append(var_name)

    _consumed_raw = set()  # raw names already taken as state variables or derived
    for eq in equations:
        eq = str(eq).strip()
        m = re.match(r"(\w+)'\s*=\s*", eq) or re.match(r"d/dt\s*\*\s*(\w+)\s*=\s*", eq) or re.match(r"(\w+)\s*=\s*", eq)
        if m:
            _consumed_raw.add(m.group(1))

    for raw_var, var_spec in variables.items():
        if raw_var in _consumed_raw:
            continue
        # Also skip if unrenamed version was consumed
        var_name = _unrename_pyrates(raw_var)

        if isinstance(var_spec, (int, float)):
            parameters[var_name] = {
                "name": var_name,
                "value": float(var_spec),
            }
        elif isinstance(var_spec, str):
            if var_spec.startswith("variable") or var_spec == "variable":
                continue  # Already handled as state variable
            # Handle input(value) syntax - treat as parameter with default value
            input_match = re.match(r"input\(([\d.e+-]+)\)", var_spec)
            if input_match:
                parameters[var_name] = {
                    "name": var_name,
                    "value": float(input_match.group(1)),
                }

    return {
        "name": name,
        "description": description,
        "state_variables": state_variables,
        "parameters": parameters,
        "derived_variables": derived_variables,
        "output": output,
    }


def from_pyrates_yaml_all(filepath: str) -> dict[str, dict]:
    """Load a PyRates YAML file and return dict of all Dynamics.

    Parameters
    ----------
    filepath : str
        Path to PyRates YAML file.

    Returns:
    -------
    dict[str, dict]
        Dictionary mapping operator names to Dynamics-compatible dicts.
        Keys are the clean names (without _op suffix).
    """
    import yaml

    with open(filepath, encoding="utf-8") as f:
        yaml_data = yaml.safe_load(f)

    dynamics_dict = {}

    for template_name, template_def in yaml_data.items():
        if not isinstance(template_def, dict):
            continue

        base = template_def.get("base", "")

        if base == "OperatorTemplate":
            dynamics_data = _parse_single_operator(template_name, template_def)
            dynamics_dict[dynamics_data["name"]] = dynamics_data

    return dynamics_dict
