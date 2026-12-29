"""How a synapse reaches the cell in Brian2: summed over connections, added at each spike, or on a sparse list of pairs."""

from __future__ import annotations

import numpy as np

from tvbo.generate.backends.brian2.units import DIMENSIONLESS_UNITS, unit_of
from tvbo.generate.printing.code import render_expression
from tvbo.specify.elaboration.connections import dense_matrix, edge_param, network_couplings
from tvbo.specify.elaboration.events import affect_assignments
from tvbo.specify.elaboration.nodes import declared_node_count
from tvbo.specify.elaboration.populations import nml_type
from tvbo.specify.records import normalize_params

EXP_ONE_TYPES = frozenset({"expOneSynapse"})


def params(dyn):
    """``{name: (value, unit)}`` for a Dynamics/edge's parameters."""
    out = {}
    for name, p in normalize_params(getattr(dyn, "parameters", None)).items():
        val = getattr(p, "value", p)
        unit = str(getattr(p, "unit", "") or "")
        out[str(name)] = (val, unit)
    return out


def refuse_unread_connections(network) -> None:
    """Raise where *network* connects its nodes by what this backend does not read: a coupling function, a connectivity no edge states, or a delay on an edge.

    The default coupling, which `elaborate` gives a model with a coupling input and a saved record then holds, only sums over the connections, so it is passed over and the connections are checked instead.
    """
    from tvbo.specify.elaboration.elaborate import is_default_coupling

    if declared_node_count(network) < 2:
        return
    couplings = [name for name, coupling in network_couplings(network).items() if not is_default_coupling(coupling)]
    if couplings:
        raise NotImplementedError(
            f"the brian2 backend connects cells by edges that each name a synapse in `dynamics` and evaluates no coupling function, so the coupling {', '.join(couplings)} would be accepted and ignored, its delays with it. "
            "Declare the connections as edges with a synapse, or run the network on a backend that evaluates its coupling (tvboptim, tvb, jax, python, pyrates)."
        )
    weights, stated = dense_matrix(network, "weight"), network._edge_matrix(lambda *_: 1.0)
    if weights is not None and np.any(weights if stated is None else np.where(stated, 0.0, weights)):
        raise NotImplementedError(
            "the brian2 backend connects cells by edges that each name a synapse in `dynamics`, so the connections this network holds as a weight matrix and states on no edge would be ignored. "
            "Declare them as edges with a synapse, or run the network on a backend that reads the matrix (tvboptim, tvb, jax, python, pyrates)."
        )
    delayed = [f"{edge.source} to {edge.target}" for edge in network._placed_edges() if edge_parameter(edge, "delay", 0.0)]
    if delayed:
        raise NotImplementedError(
            f"the brian2 backend delivers every spike within the step it is fired in, so the `delay` on the edge from {', '.join(delayed)} would be ignored. Remove the delay, or run the network on a backend that integrates it."
        )


def edge_weight(edge):
    """The per-connection ``weight`` on an edge (1.0 if absent or valueless)."""
    return edge_parameter(edge, "weight", 1.0)


def edge_parameter(edge, name, default):
    """A named scalar off an edge as a float (or ``default``); see `tvbo.specify.elaboration.connections.edge_param`."""
    val = edge_param(edge, name)
    return float(val) if val is not None else default


def symbols_of(names):
    """``{name: Symbol}`` for a dynamics' declared *names*: the locals its expressions parse against."""
    import sympy as sp

    return {n: sp.Symbol(n) for n in names}


def membrane_of(syn):
    """The post-synaptic state variable *syn* reads and delivers to: its one declared coupling input, else the NeuroML ``v`` an expOneSynapse reads."""
    inputs = [str(name) for name in getattr(syn, "coupling_inputs", None) or {}]
    if len(inputs) == 1:
        return inputs[0]
    if not inputs and nml_type(syn, "") in EXP_ONE_TYPES:
        return "v"
    raise NotImplementedError(
        f"Synapse {getattr(syn, 'name', syn)!r} declares the coupling inputs {inputs}; the brian2 backend reads the post-synaptic state variable a synapse delivers to from exactly one."
    )


def delivered_membrane(syn, pop):
    """The state variable of the cell population *pop* that *syn* delivers to, or raise naming the synapse, the cell and the variable the cell does not declare."""
    membrane = membrane_of(syn)
    if membrane not in (pop["dyn"].state_variables or {}):
        raise NotImplementedError(
            f"Synapse {getattr(syn, 'name', syn)!r} delivers to the state variable {membrane!r}, which the cell {pop['dyn_name']!r} does not declare."
        )
    return membrane


def parse_with(rhs, syms):
    """A declared right-hand side as a SymPy expression, its names bound to *syms* rather than to SymPy built-ins."""
    from tvbo.specify.equations.expression import parse_eq

    return parse_eq(rhs, local_dict=syms)


def _inline_derived(dvs, syms):
    """The synapse current ``i`` with every derived variable it references substituted in, to a fixed point."""
    dv_exprs = {n: parse_with(dv.equation, syms) for n, dv in dvs.items()}
    i_expr = dv_exprs["i"]
    for _ in range(len(dv_exprs) + 1):
        sub = {syms[n]: e for n, e in dv_exprs.items() if n != "i" and syms[n] in i_expr.free_symbols}
        if not sub:
            break
        i_expr = i_expr.subs(sub)
    return i_expr


def _linear_gate(i_expr, svs, syms):
    """The state variables the current ``i`` references, and whether ``i`` is linear in them.

    Returns ``(gates, linear)``. *linear* holds only for exactly one gate in which ``i`` is linear with no offset, ``i = coeff(v) * gate``: the form both a population sum and a delivered conductance need.
    """
    import sympy as sp

    gates = [n for n in svs if syms[n] in i_expr.free_symbols]
    if len(gates) != 1:
        return gates, False
    g = syms[gates[0]]
    return gates, not (sp.simplify(sp.diff(i_expr, g)).has(g) or sp.simplify(i_expr.subs(g, 0)) != 0)


def _affect_assignments(events, syms):
    """Every ``lhs = rhs`` the synapse's events assign, in declared order, as ``(lhs, parsed rhs)``."""
    return [(lhs, parse_with(rhs, syms)) for ev in events.values() for lhs, rhs in affect_assignments(ev)]


def _event_driven_lines(names, svs, syms):
    """The per-synapse ``(event-driven)`` equations of the state variables *names*, with their initial values and every name the equations reference."""
    lines, init, refs = [], {}, set()
    for n in names:
        rhs = parse_with(svs[n].equation, syms)
        refs |= {s.name for s in rhs.free_symbols}
        lines.append(f"d{n}/dt = {render_expression(str(rhs), format='brian2')} : 1 (event-driven)")
        iv = getattr(svs[n], "initial_value", None)
        if iv is not None:
            init[n] = float(iv)
    return lines, init, refs


def on_pre(steps, deliver):
    """One edge's ``on_pre`` code: each delivered increment written by *deliver*, each synapse-local update as it stands, in declared order."""
    return "\n".join(deliver(increment) if increment is not None else update for increment, update in steps)


def summed_form(syn, sparams):
    """The edge-independent reduction of an all-to-all custom conductance synapse.

    Its parsed gate ODEs and spike-event assignments, and the current ``i`` with the derived variables inlined, required to be linear in its one gate because an all-to-all conductance is delivered as a population sum.
    """
    svs, dvs = syn.state_variables, syn.derived_variables
    if not svs:
        raise NotImplementedError(f"Synapse {getattr(syn, 'name', syn)!r}: no state variables to render.")
    if "i" not in dvs:
        raise NotImplementedError(f"Synapse {getattr(syn, 'name', syn)!r}: no current derived variable 'i'.")
    membrane = membrane_of(syn)
    syms = symbols_of([*svs, *dvs, *sparams, membrane])
    odes = {n: parse_with(sv.equation, syms) for n, sv in svs.items()}
    affects = _affect_assignments(syn.events, syms)
    i_expr = _inline_derived(dvs, syms)
    summed, linear = _linear_gate(i_expr, svs, syms)
    if len(summed) != 1:
        raise NotImplementedError(
            f"Synapse {getattr(syn, 'name', syn)!r}: the current must reference exactly one gating "
            f"variable to lower to a population sum, found {summed}."
        )
    if not linear:
        raise NotImplementedError(
            f"Synapse {getattr(syn, 'name', syn)!r}: current is not linear in the gating variable "
            f"{summed[0]!r}; an all-to-all population sum requires linearity."
        )
    return {"syms": syms, "odes": odes, "affects": affects, "i": i_expr, "gate": summed[0], "membrane": membrane}


def delta_form(syn, sparams, edge_idx):
    """The edge-independent reduction of an instantaneous (delta) PSC synapse.

    Its per-synapse STP equations, and its spike event as ``on_pre`` steps for `on_pre`: the membrane jump kept as its bare increment, for each edge to scale by its own weight. The membrane is the state variable the synapse reads (`membrane_of`), ``v`` below. The jump is delivered as ``v_post += weight * (increment) * mV``, the weight carrying the mV amplitude, so the increment must be dimensionless: one that holds a residual ``v`` or a parameter with a voltage or current unit is rejected here, as the membrane-noise path does, rather than failing deep inside Brian2.
    """
    import sympy as sp

    svs = syn.state_variables
    membrane = membrane_of(syn)
    syms = symbols_of([*svs, *sparams, membrane])
    # Short-term-plasticity vars (all state vars — a delta synapse has no conductance gate) become per-synapse (event-driven) equations.
    model_lines, init, syn_ref = _event_driven_lines(list(svs), svs, syms)
    steps, delivered = [], False
    for lhs, expr in _affect_assignments(syn.events, syms):
        if lhs == membrane:  # deliver the membrane jump
            incr = sp.simplify(expr - syms[membrane])
            unitful = sorted(
                s.name
                for s in incr.free_symbols
                if s.name == membrane or (s.name in sparams and unit_of(sparams[s.name]) not in DIMENSIONLESS_UNITS)
            )
            if unitful:
                raise NotImplementedError(
                    f"Delta synapse (edge {edge_idx}): the membrane-jump increment "
                    f"'{incr}' is not dimensionless (unit-valued: {unitful}). The jump is "
                    f"delivered as '{membrane}_post += weight*(increment)*mV', so put the mV "
                    f"amplitude in the edge weight and keep the event increment "
                    f"dimensionless (e.g. '{membrane} = {membrane} + u*x')."
                )
            syn_ref |= {s.name for s in incr.free_symbols}
            steps.append((render_expression(str(incr), format="brian2"), None))
            delivered = True
        elif lhs in svs:  # synapse-local STP update
            syn_ref |= {s.name for s in expr.free_symbols}
            steps.append((None, f"{lhs} = {render_expression(str(expr), format='brian2')}"))
    if not delivered:
        raise NotImplementedError(
            f"Delta synapse (edge {edge_idx}): its spike event must assign the post-synaptic "
            f"membrane {membrane!r} (e.g. '{membrane} = {membrane} + J*u*x') to deliver a jump; none found."
        )
    syn_consts = {p: sparams[p] for p in sparams if p in syn_ref}
    return {"model": "\n".join(model_lines), "steps": steps, "syn_consts": syn_consts, "init": init, "membrane": membrane}


def sparse_form(syn, sparams, edge_idx):
    """The edge-independent reduction of a custom conductance synapse on a sparse projection.

    The current ``i`` must be linear in one gate whose ODE is a pure decay; the remaining state is per-synapse STP. Returns the current and the gate ODE for each edge to rename onto its own post-synaptic conductance, the STP equations, and the spike event as ``on_pre`` steps for `on_pre`, the conductance increment kept bare for each edge to scale by its own weight.
    """
    import sympy as sp

    svs, dvs = syn.state_variables, syn.derived_variables
    if "i" not in dvs:
        raise NotImplementedError(f"Sparse synapse (edge {edge_idx}): no current derived variable 'i'.")
    membrane = membrane_of(syn)
    syms = symbols_of([*svs, *dvs, *sparams, membrane])
    # Inline derived variables into i; the single state var in i is the gate g (linear).
    i_expr = _inline_derived(dvs, syms)
    gate, linear = _linear_gate(i_expr, svs, syms)
    if len(gate) != 1:
        raise NotImplementedError(
            f"Sparse synapse (edge {edge_idx}): the current must reference exactly one gating variable, found {gate}."
        )
    g = gate[0]
    gsym = syms[g]
    if not linear:
        raise NotImplementedError(f"Sparse synapse (edge {edge_idx}): current is not linear in the gate {g!r}.")

    # The gate ODE must be a pure decay -g/tau (params only) — sparse delivery accumulates onto a decaying post-synaptic conductance; a saturating gate (e.g. NMDA) cannot.
    g_ode = parse_with(svs[g].equation, syms)
    param_syms = {syms[p] for p in sparams}
    if (
        sp.simplify(g_ode.subs(gsym, 0)) != 0
        or sp.simplify(sp.diff(g_ode, gsym)).has(gsym)
        or not (g_ode.free_symbols - {gsym}) <= param_syms
    ):
        raise NotImplementedError(
            f"Sparse synapse (edge {edge_idx}): gate {g!r} ODE {str(svs[g].equation.rhs)!r} "
            f"is not a pure decay -{g}/tau; the sparse path needs a decaying post-synaptic conductance "
            f"(use all_to_all for a saturating summed gate)."
        )

    # Synapse-side: the OTHER state vars (u, x) are per-synapse (event-driven).
    stp_vars = [n for n in svs if n != g]
    model_lines, init, syn_ref = _event_driven_lines(stp_vars, svs, syms)

    # The spike event, in the recipe's declared order: the g-increment is delivered to the post-synaptic conductance, u/x updates run on the synapse.
    steps = []
    for lhs, expr in _affect_assignments(syn.events, syms):
        syn_ref |= {s.name for s in expr.free_symbols} - {g}
        if lhs == g:  # deliver the increment (rhs - g)
            steps.append((render_expression(str(sp.simplify(expr - gsym)), format="brian2"), None))
        elif lhs in stp_vars:  # synapse-local STP update
            steps.append((None, f"{lhs} = {render_expression(str(expr), format='brian2')}"))
    syn_consts = {p: sparams[p] for p in sparams if p in syn_ref}
    return {
        "syms": syms,
        "membrane": membrane,
        "gate": g,
        "i": i_expr,
        "g_ode": g_ode,
        "model": "\n".join(model_lines),
        "steps": steps,
        "syn_consts": syn_consts,
        "init": init,
    }
