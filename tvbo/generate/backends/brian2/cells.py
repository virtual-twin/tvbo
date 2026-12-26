"""A model as a Brian2 neuron group: its equations, its threshold and its reset."""

from __future__ import annotations

from tvbo.generate.backends.brian2.synapses import params, parse_with, symbols_of
from tvbo.generate.backends.brian2.units import base_unit
from tvbo.generate.printing.code import render_expression
from tvbo.specify.elaboration.events import affect_assignments, pure_resets, unapplied_event_reason
from tvbo.specify.elaboration.noise import noise_processes, noise_sigma
from tvbo.specify.elaboration.values import initial_value
from tvbo.specify.records import keyed_items, normalize_params


def _membrane_noise_sigma(nz):
    """The Gaussian white-noise amplitude of the noise *nz* that drives a cell's state variable, as ``(value, unit)``.

    The standard-deviation scale σ of an additive Gaussian white-noise current (the Mongillo ``σ_ext·η(t)`` external drive), with the unit its declaration carries.
    Returns None when it declares no positive amplitude.
    """
    sigma = noise_sigma(nz)
    if not sigma:
        return None
    # The unit belongs to whichever spelling carried the value, not always `intensity`.
    source = normalize_params(getattr(nz, "parameters", None)).get("sigma") or getattr(nz, "intensity", None)
    return float(sigma), str(getattr(source, "unit", "") or "mV")


def cell_of(dyn_name, dyn, ts_factor, noise=None):
    """The Brian2 form of a cell population's own dynamics, read from its declaration under whatever names it uses.

    Every state variable's equation annotated with its unit, and held through the refractory period where the spike event resets it without reading it (`pure_resets`); the derived variables; the threshold and reset of its one event with a condition; the opening each state variable declares; the one noisy state variable; and the drive, named by its one coupling input. A cell that declares no unit on any state variable is unitless: its equations are per declared time unit, *ts_factor* ms.
    """
    import sympy as sp

    svs = dyn.state_variables or {}
    units = {str(name): str(getattr(sv, "unit", None) or "") for name, sv in svs.items()}
    unitless = not any(units.values())
    if not unitless and not all(units.values()):
        raise NotImplementedError(
            f"Cell dynamics {dyn_name!r} declares no unit on {sorted(n for n, u in units.items() if not u)} and one on its other state variables; the brian2 backend annotates each equation with its variable's unit, so declare one on every state variable (dimensionless where it has none)."
        )
    spikes = [
        (str(n), ev)
        for n, ev in keyed_items(getattr(dyn, "events", None), "events")
        if getattr(getattr(ev, "condition", None), "rhs", None)
    ]
    if len(spikes) != 1:
        raise NotImplementedError(
            f"the brian2 backend builds a cell population around the one event whose condition its threshold tests, and the cell {dyn_name!r} declares {len(spikes)} such events{': ' if spikes else ''}{', '.join(n for n, _ in spikes)}."
        )
    event_name, event = spikes[0]
    inputs = [str(n) for n in dyn.coupling_inputs or {}]
    syms = symbols_of([*units, *params(dyn), *(str(n) for n in dyn.derived_variables or {}), *inputs])
    for name, ev in keyed_items(getattr(dyn, "events", None), "events"):
        assigned = affect_assignments(ev)
        reason = assigned and unapplied_event_reason(
            ev, assigned, list(units), syms, "a state variable, a parameter, a derived variable or the coupling input"
        )
        if reason:
            raise NotImplementedError(
                f"the brian2 backend applies a cell's event as its threshold and reset, which evaluate the cell's state variables, parameters, derived variables and coupling input, and cannot apply event {str(name)!r}, which sets {ev.affect.rhs}: {reason}."
            )
    condition = parse_with(event.condition, syms)
    if not isinstance(condition, sp.core.relational.Relational):
        raise NotImplementedError(
            f"the brian2 backend tests an event's condition as its threshold, and the condition {event.condition.rhs} of event {event_name!r} is not a comparison."
        )
    assignments = affect_assignments(event)
    held = pure_resets(assignments)
    noisy = {name: sigma for name, nz in noise_processes(dyn, noise).items() if (sigma := _membrane_noise_sigma(nz))}
    if len(noisy) > 1:
        raise NotImplementedError(
            f"Cell {dyn_name!r} declares noise on {sorted(noisy)}; the brian2 backend draws one white-noise term per cell."
        )
    if len(inputs) > 1:
        raise NotImplementedError(
            f"Cell {dyn_name!r} declares the coupling inputs {inputs}; the brian2 backend sums every synaptic current into one."
        )
    scale = f" / ({ts_factor} * ms)" if unitless else ""

    def brian2(expr):
        return render_expression(str(expr), format="brian2")

    return {
        "state_odes": [
            (
                str(name),
                f"({brian2(sv.equation.rhs)}){scale}",
                "1" if unitless else base_unit(units[str(name)]),
                str(name) in held,
            )
            for name, sv in svs.items()
        ],
        "derived": {
            str(name): (brian2(dv.equation.rhs), "1" if unitless else base_unit(str(getattr(dv, "unit", None) or "")))
            for name, dv in (dyn.derived_variables or {}).items()
        },
        "threshold": f"{brian2(condition.lhs)} {condition.rel_op} {brian2(condition.rhs)}",
        "reset": [f"{lhs} = {brian2(parse_with(rhs, syms))}" for lhs, rhs in assignments],
        "init": {str(name): (initial_value(sv), units[str(name)]) for name, sv in svs.items()},
        "noise_var": next(iter(noisy), None),
        "noise_sigma": next(iter(noisy.values()), None),
        "drive": inputs[0] if inputs else None,
        "unitless": unitless,
    }


def assemble_eqs(pop):
    """The Brian2 ``Equations`` block for a cell population.

    Each state variable's ODE + the summed drive named by the cell's coupling input + its derived variables + the pre-synaptic gate ODEs (dimensionless) + any linked summed-gate variables. A conductance-based cell's drive is a current (``amp``); a current-based cell (one declaring a membrane time constant ``tau_m``, whose membrane is ``(-v + ... + iSyn)/tau_m``) has a voltage drive (``volt``) — the Mongillo/Amit-Brunel form; a unitless cell's drive is a number.
    """
    drive_unit = "1" if pop["unitless"] else "volt" if "tau_m" in pop["cell_params"] else "amp"
    noisy = pop["noise_var"]
    # Additive Gaussian white noise: the faithful discretisation of the current-based SDE tau*dv = -v + ... + sigma*eta(t) is dv/dt += sigma*xi/sqrt(tau_m) (stationary std sigma/sqrt(2)), which only the current-based form, with its one tau_m, defines.
    if noisy is not None and "tau_m" not in pop["cell_params"]:
        raise NotImplementedError(
            f"Cell {pop['name']!r} declares membrane noise but no 'tau_m'. The additive "
            "white-noise discretisation sigma*xi/sqrt(tau_m) is defined only for the "
            "current-based membrane form (tau_m*dv/dt = -v + ...); a conductance-based "
            "cell has no single membrane time constant. Add tau_m or remove the noise."
        )
    lines = [
        f"d{name}/dt = {rhs}{f' + noise_sigma_{name} * xi * tau_m**-0.5' if name == noisy else ''} : {unit}{' (unless refractory)' if held else ''}"
        for name, rhs, unit, held in pop["state_odes"]
    ]
    if pop["drive"] is not None:
        zero = {"volt": "0*mV", "amp": "0*amp", "1": "0"}[drive_unit]
        terms = " + ".join(f"({t})" for t in pop["current_terms"]) or zero
        lines.append(f"{pop['drive']} = {terms} : {drive_unit}")
    elif pop["current_terms"]:
        raise NotImplementedError(
            f"Cell {pop['name']!r} receives synaptic or input currents and declares no coupling input to sum them into."
        )
    for name, (rhs, unit) in pop["derived"].items():
        lines.append(f"{name} = {rhs} : {unit}")
    for gate, rhs in pop["gate_odes"].items():
        lines.append(f"d{gate}/dt = {rhs} : 1")
    for svar in pop["linked"]:
        lines.append(f"{svar} : 1 (linked)")
    for mvar in pop["masks"]:
        lines.append(f"{mvar} : 1 (constant)")  # per-neuron 0/1 random-subset stim mask
    return "\n".join(lines)


def reset_code(pop):
    """The Brian2 reset statement: the spike event's assignments, then the pre-synaptic gate increments."""
    return "; ".join([*pop["reset"], *(f"{gate} = {incr}" for gate, incr in pop["gate_increments"].items())])
