"""Native Brian2 backend for small-scale spiking networks.

Consumes the shared small-scale lowering core (:mod:`tvbo.specify.elaboration.populations`) and emits a Brian2 point-neuron network. The maths is printed through the shared SymPy printer (``render_expression(..., format="brian2")``); this adapter adds only the Brian2 role vocabulary and the synapse rendering.

Two connectivity lowerings, chosen per edge by the ``connectivity`` rule:

**all_to_all → O(N) population sums.** Every post-synaptic neuron sees the same sum over pre-synaptic gating, so the gate lives on the *pre-synaptic* neuron and a size-1 "hub" `NeuronGroup` accumulates the population sum once (via a ``(summed)`` `Synapses`), read by every post-synaptic neuron through a ``linked_var``. This is the hand-written Deco 2014 `deco_column.py` structure — it runs the 160E+40I column in seconds where the enumerated LEMS network needs ~190 s per 100 ms in jLEMS.

**random / one_to_one → real sparse `Synapses`.** A genuinely sparse projection cannot be a single population sum (each target sees a different subset), so it is emitted as a Brian2 `Synapses` with ``connect(p=…)`` / ``connect(j='i')``. Following the canonical Brian2 idioms: the delivered conductance decays on the *post-synaptic* `NeuronGroup` (``dg/dt=-g/tau``) and is incremented event-driven by ``on_pre`` (spike-gated, not summed every step); short-term-plasticity state (u, x) lives *on the synapse* as ``(event-driven)`` variables, mutated in ``on_pre`` in the recipe's declared order, so any facilitation/depression convention is honoured per connection.

Supported synapse forms:
  * ``neuroml:expOneSynapse`` — single-exponential conductance (AMPA, GABA), either lowering;
  * a custom conductance synapse extending ``baseConductanceBasedSynapse`` whose current is *linear* in a single gate: all_to_all lowers any such gate (e.g. the saturating NMDA with Mg block); the sparse path additionally requires that gate to be a pure decaying conductance (``dg/dt=-g/tau``), with the remaining state variables the per-synapse STP;
  * ``neuroml:poissonFiringSynapse`` — independent Poisson background → `PoissonInput`.

Anything outside this set (non-Poisson spike sources, constant-current inputs, a summed-gate current nonlinear in its gate, or a sparse synapse whose gate is not a pure decay) raises a clear ``NotImplementedError`` rather than mis-simulating.
"""

from __future__ import annotations

from tvbo.generate.backends.base import BaseAdapter
from tvbo.generate.backends.brian2.cells import cell_of
from tvbo.generate.backends.brian2.synapses import (
    EXP_ONE_TYPES,
    delivered_membrane,
    delta_form,
    edge_parameter,
    edge_weight,
    membrane_of,
    on_pre,
    params,
    refuse_unread_connections,
    sparse_form,
    summed_form,
)
from tvbo.generate.printing.code import render_expression
from tvbo.specify.elaboration.integration import integration_window
from tvbo.specify.elaboration.nodes import dynamics_library, group_nodes_by_dynamics
from tvbo.specify.elaboration.populations import (
    EVENT_SOURCE_TYPES,
    POISSON_INPUT_TYPES,
    classify_node_role,
    nml_type,
    safe_id,
    shift_onset,
)
from tvbo.specify.elaboration.starts import refuse_state_distribution
from tvbo.specify.units import time_unit_factor

# ── Brian2 role vocabulary ────────────────────────────────────────────
_PULSE_TYPES = frozenset({"pulseGenerator", "pulseGeneratorDL"})
"""Timed current pulses, which lower to a rectangular current window (delay, duration, amplitude)."""

_BRIAN2_ROLE_VOCAB = {
    "current_input": _PULSE_TYPES | {"sineGenerator", "rampGenerator"},
    "event_source": POISSON_INPUT_TYPES | EVENT_SOURCE_TYPES,
}
"""The inputs Brian2 tells apart from cell populations. Poisson inputs lower to a `PoissonInput` and pulses to a current window; sine and ramp generators and the other spike sources are recognised so that they raise, rather than being mistaken for a cell population with no spike event."""
# Observation probe for recording synapse-internal state (u, x): how many source neurons to sample for the population trace, and how coarsely to record it. STP variables evolve on the tauF/tauD (100s of ms) scale, so a 1 ms record step is ample and keeps the trace small.
_PROBE_SAMPLE = 200
_PROBE_RECORD_DT_MS = 1.0


def _sample_indices(n, k):
    """Up to ``k`` distinct evenly-spaced indices in ``[0, n)`` (all of them if k >= n)."""
    if k >= n:
        return list(range(n))
    if k <= 1:
        return [0]
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


# A generated Brian2 script states every duration in ms, so declared times convert onto it.
_BRIAN2_CLOCK = {"time_unit": "ms"}

# ── Symbolic synapse reduction ────────────────────────────────────────


class Brian2Adapter(BaseAdapter):
    """Writes a small-scale spiking network as a native Brian2 script."""

    TEMPLATE = "tvbo-brian2-experiment.py.mako"

    # ── Analysis: declarative network → Brian2 build description ────────

    def prepare_context(self):
        """Reduce the experiment to a backend-neutral Brian2 build description.

        Returns the dict the template renders: ``populations`` (per cell pop: eqs data, namespace, poisson, size) and their ``sizes``, ``hubs`` (summed-gate accumulators), ``synapses`` and ``probes`` (sparse projections and their observation probes), the clock (``dt_ms``, the settle ``transient_ms``, the ``measured_ms`` window after it and their sum ``total_ms``), and the validated continuation ``ramp`` or None. Each cell population is built from its own declaration (`cell_of`). A declared initial-state distribution is refused, since each cell and each synapse opens at the initial value each of its state variables declares.
        """
        exp = self.experiment
        for dynamics in dynamics_library(exp).values():
            refuse_state_distribution(
                dynamics.state_variables or {},
                "brian2",
                "opens each cell and each synapse at the initial value each of its state variables declares",
            )
        network = exp.network
        refuse_unread_connections(network)
        dyn_lib = getattr(network, "dynamics", None) or {}
        nodes = getattr(network, "nodes", None) or []
        edges = getattr(network, "edges", None) or []

        integration = getattr(exp, "integration", None)
        ts_factor = float(time_unit_factor((network, integration, exp), _BRIAN2_CLOCK))
        window = integration_window(self.experiment)
        dt_ms = window["dt"] * ts_factor
        measured_ms = window["duration"] * ts_factor
        transient_ms = window["transient_time"] * ts_factor

        default_name = getattr(exp.dynamics, "name", None) or "dynamics"
        groups = group_nodes_by_dynamics(nodes, default_name)

        # Classify node roles and record per-node populations / sources.
        cell_pop_of_node = {}  # node_id -> pop name
        poisson_of_node = {}  # node_id -> (dyn_name, dyn_obj)
        pulse_of_node = {}  # node_id -> (dyn_name, dyn_obj)  (timed current pulse)
        populations = {}  # pop name -> descriptor
        for dyn_name, gnodes in groups.items():
            # An experiment with no node library — one population declared by `dynamics:` alone — names its cell type by the default name.
            dyn_obj = dyn_lib.get(dyn_name) or (exp.dynamics if dyn_name == default_name else None)
            role, nml = classify_node_role(dyn_name, dyn_obj, _BRIAN2_ROLE_VOCAB)
            if role == "event_source":
                if nml not in POISSON_INPUT_TYPES:
                    raise NotImplementedError(
                        f"Brian2 backend does not yet handle the spike source {nml!r} "
                        f"(dynamics {dyn_name!r}); only Poisson backgrounds are supported."
                    )
                for node in gnodes:
                    poisson_of_node[getattr(node, "id", 0)] = (dyn_name, dyn_obj)
                continue
            if role == "current_input":
                # A deterministic timed current pulse (delay/duration/amplitude) — the declarative loading / nonspecific-readout drive. Recorded here and lowered to a time-gated current term on its target population(s) in the edge loop.
                if nml not in _PULSE_TYPES:
                    raise NotImplementedError(
                        f"Current input {nml!r} (dynamics {dyn_name!r}) is not yet wired for "
                        f"Brian2; only the timed pulse {sorted(_PULSE_TYPES)} is supported."
                    )
                for node in gnodes:
                    pulse_of_node[getattr(node, "id", 0)] = (dyn_name, dyn_obj)
                continue
            # A cell population — ONE per node, so same-dynamics nodes in different areas stay separate (a two-area network keeps its two E pools distinct and its long-range projection connects only the right pair). The clean dynamics name is kept when a single node uses that dynamics; when several do, the node id disambiguates (ExcitatoryCell_2 / ExcitatoryCell_6) so the single-column output keys are unchanged.
            cell = cell_of(dyn_name, dyn_obj, ts_factor, getattr(integration, "noise", None))
            base = safe_id(dyn_name)
            for node in gnodes:
                node_id = getattr(node, "id", 0)
                pop = base if len(gnodes) == 1 else f"{base}_{node_id}"
                populations[pop] = {
                    "name": pop,
                    "dyn_name": dyn_name,
                    "dyn": dyn_obj,
                    "node_id": node_id,
                    "size": int(getattr(node, "size", 1) or 1),
                    **cell,
                    "cell_params": params(dyn_obj),
                    "gate_odes": {},  # var -> rhs (dimensionless)
                    "gate_increments": {},  # var -> rhs (in reset)
                    "linked": {},  # S_var -> (hub name, hub field)
                    "current_terms": [],  # list of current-expression strings summed into the drive
                    "poisson": [],  # {"gate", "rate": (v,u), "weight"}
                    "namespace": {},  # const name -> (value, unit)
                    "masks": {},  # per-neuron 0/1 subset mask var -> fraction (random pulse)
                }
                if cell["noise_var"] is not None:
                    populations[pop]["namespace"][f"noise_sigma_{cell['noise_var']}"] = cell["noise_sigma"]
                cell_pop_of_node[node_id] = pop

        hubs = {}  # hub name -> {"source_pop", "gate", "summed_var"} (all_to_all)
        synapses = []  # sparse Synapses descriptors (random / one_to_one)
        probes = []  # observation probes for synapses with recorded internal state (u, x)
        weight_handles = {}  # edge label -> [(target pop, namespace key holding that edge's weight)]
        forms = {}  # synapse name -> its edge-independent symbolic reductions, shared by every edge it serves

        for edge_idx, edge in enumerate(edges):
            src = getattr(edge, "source", None)
            tgt = getattr(edge, "target", None)
            if src is None or tgt is None:
                continue
            src, tgt = int(src), int(tgt)
            rule = getattr(edge, "connectivity", None)
            rule_norm = str(rule).lower().replace("-", "_") if rule is not None else None
            weight = edge_weight(edge)

            # ── Poisson background edge → PoissonInput on the target's ext gate ──
            if src in poisson_of_node:
                if tgt not in cell_pop_of_node:
                    continue
                bg_name, bg_obj = poisson_of_node[src]
                self._add_poisson(populations[cell_pop_of_node[tgt]], bg_name, bg_obj, dyn_lib, weight)
                continue

            # ── Timed current pulse edge → a rectangular current window on the target ──
            if src in pulse_of_node:
                if tgt not in cell_pop_of_node:
                    continue
                pulse_name, pulse_obj = pulse_of_node[src]
                self._add_current_pulse(
                    populations[cell_pop_of_node[tgt]],
                    pulse_name,
                    pulse_obj,
                    weight,
                    edge,
                    edge_idx,
                    rule_norm,
                    transient_ms,
                )
                continue

            if src not in cell_pop_of_node or tgt not in cell_pop_of_node:
                continue

            src_pop = cell_pop_of_node[src]
            tgt_pop = cell_pop_of_node[tgt]
            edge_dyn = getattr(edge, "dynamics", None)
            syn = dyn_lib.get(str(edge_dyn)) if edge_dyn is not None else None
            if syn is None:
                raise NotImplementedError(f"Edge {edge_idx} has no resolvable synapse dynamics.")
            delivered_membrane(syn, populations[tgt_pop])
            prefix = safe_id(getattr(edge_dyn, "name", None) or str(edge_dyn))
            memo = forms.setdefault(str(edge_dyn), {})

            if rule_norm == "all_to_all":
                self._add_conductance_synapse(populations, hubs, src_pop, tgt_pop, syn, prefix, weight, memo)
                if getattr(edge, "label", None):
                    weight_handles.setdefault(str(edge.label), []).append((tgt_pop, f"w_{src_pop}__{prefix}"))
            elif rule_norm in ("random", "one_to_one"):
                self._add_sparse_synapse(
                    populations, synapses, probes, src_pop, tgt_pop, syn, prefix, weight, edge, edge_idx, rule_norm, memo
                )
            else:
                shown = "none (a single explicit connection)" if rule is None else repr(rule)
                raise NotImplementedError(
                    f"Brian2 backend handles all_to_all, random and one_to_one projections; "
                    f"edge {edge_idx} has connectivity {shown}."
                )

        return {
            "label": getattr(exp, "label", None),
            "populations": populations,
            "sizes": {name: pop["size"] for name, pop in populations.items()},
            "hubs": hubs,
            "synapses": synapses,
            "probes": probes,
            # `duration` is the MEASURED window and `transient_time` is prepended to it, so the run is their sum and raising the settle never shortens the data.
            "measured_ms": measured_ms,
            "transient_ms": transient_ms,
            "total_ms": transient_ms + measured_ms,
            "dt_ms": dt_ms,
            "weight_handles": weight_handles,
            "ramp": self._ramp_spec(weight_handles, populations, measured_ms),
            "seed": getattr(getattr(exp, "execution", None), "random_seed", None),
        }

    def _ramp_spec(self, weight_handles, populations, measured_ms):
        """The declared quasi-static ramp, or None when the experiment declares no such protocol.

        An `Exploration` with ``strategy: continuation`` is a protocol rather than a grid: its single axis lists the values in the ORDER they are applied and the simulator state carries from one point to the next, so a hysteresis loop is declared by listing the parameter up and back down. Each point settles for the declared ``transient_time`` and then measures for the integration ``duration``, which must therefore be positive. The axis addresses one labelled projection's weight as ``network.edges.<label>.weight``, which is what keeps the sweep off every other synapse of the same dynamics.
        """
        expls = getattr(self.experiment, "explorations", None) or {}
        items = list(expls.items()) if hasattr(expls, "items") else [(getattr(e, "name", None), e) for e in expls]
        ramps = [(n, e) for n, e in items if str(getattr(e, "strategy", "") or "") == "continuation"]
        if not ramps:
            return None
        if len(ramps) > 1:
            raise NotImplementedError(f"Brian2 backend runs one continuation ramp per experiment; got {len(ramps)}.")
        name, expl = ramps[0]
        space = getattr(expl, "space", None) or []
        axes = list(space.values()) if hasattr(space, "values") else list(space)
        if len(axes) != 1:
            raise NotImplementedError(
                f"A continuation ramp is a single ordered protocol, so exploration {name!r} takes "
                f"exactly one axis; it declares {len(axes)}."
            )
        axis = axes[0]
        values = getattr(axis, "explored_values", None)
        if not values:
            raise ValueError(
                f"Exploration {name!r} is a continuation ramp, so its axis must list "
                f"`explored_values` — the order they are applied IS the protocol."
            )
        parameter = str(getattr(axis, "parameter", ""))
        parts = parameter.split(".")
        if len(parts) != 4 or parts[:2] != ["network", "edges"] or parts[3] != "weight":
            raise NotImplementedError(
                f"Brian2 ramps address a labelled projection's weight as "
                f"'network.edges.<label>.weight'; exploration {name!r} sweeps {parameter!r}."
            )
        label = parts[2]
        if label not in weight_handles:
            known = sorted(weight_handles) or ["(none — no edge carries a label)"]
            raise KeyError(f"No all-to-all edge is labelled {label!r}; labelled projections are {known}.")
        if measured_ms <= 0:
            raise ValueError(
                f"ramp {str(name)!r} measures a firing rate over integration.duration, which is "
                f"{measured_ms:g} — there is no window to count spikes in. `duration` is the MEASURED window "
                "and `transient_time` is the settle prepended to it, so a point that should only relax "
                "wants transient_time, not duration: 0."
            )
        record = [str(r) for r in (getattr(expl, "record", None) or [])]
        keep = {r[len("firing_rate_") :] for r in record if r.startswith("firing_rate_")}
        return {
            "name": str(name),
            "parameter": parameter,
            "values": [float(v) for v in values],
            "handles": weight_handles[label],
            # The populations whose rates the ramp reports: those its `record` names, or every one when it names none.
            "populations": [p for p in populations if not keep or p in keep],
        }

    def _add_poisson(self, pop, bg_name, bg_obj, dyn_lib, weight):
        """Wire a Poisson background: an external gate + a PoissonInput driving it.

        The per-edge ``weight`` scales the delivered conductance (outside the gate), matching the recurrent-synapse convention.
        """
        bp = params(bg_obj)
        syn_ref = bp.get("synapse", (None, ""))[0]
        ext_syn = dyn_lib.get(str(syn_ref)) if syn_ref else None
        if ext_syn is None:
            raise NotImplementedError(f"Poisson background {bg_name!r} references unknown synapse {syn_ref!r}.")
        sp_ = params(ext_syn)
        gate = f"s_ext_{safe_id(bg_name)}"
        pop["gate_odes"][gate] = f"-{gate} / tau_{gate}"
        pop["namespace"][f"tau_{gate}"] = sp_.get("tauDecay", (2.0, "ms"))
        pop["namespace"][f"gbase_{gate}"] = sp_.get("gbase", (1.0, "nS"))
        pop["namespace"][f"erev_{gate}"] = sp_.get("erev", (0.0, "mV"))
        pop["namespace"][f"w_{gate}"] = (weight, "dimensionless")
        membrane = delivered_membrane(ext_syn, pop)
        pop["current_terms"].append(f"w_{gate} * gbase_{gate} * (erev_{gate} - {membrane}) * {gate}")
        pop["poisson"].append({"gate": gate, "rate": bp.get("averageRate", (2400.0, "Hz")), "weight": 1.0})

    def _add_current_pulse(self, pop, pulse_name, pulse_obj, weight, edge, edge_idx, rule_norm, transient_ms=0.0):
        """Wire a deterministic timed current pulse onto a target population.

        A ``pulseGenerator`` (delay, duration, amplitude) becomes a rectangular current window summed into ``iSyn``: ``w * amplitude`` for ``delay <= t < delay + duration``, zero otherwise, added to every neuron of the population. This is the declarative loading / nonspecific-readout drive — deterministic, so it is identical between the in-process run and the generated script. The per-edge ``weight`` scales the amplitude (a uniform nonspecific readout uses ``weight = 1``); when several pulse edges target the same population their windows sum, each keeping its own weight.

        A `random` edge instead drives only a random SUBSET, ``connection_probability`` of the population — the paper's nonspecific input to 15% of the excitatory neurons — as a per-neuron 0/1 mask drawn once from the seeded RNG, so run and rendered script are identical. The mask is per EDGE, so two random pulse edges onto one population are two independent subsets. Any other connectivity rule raises, as it does for a synapse edge.

        The declared ``delay`` is on the MEASUREMENT clock, as a declared onset is in every other backend: a pulse at 300 ms fires 300 ms into the measured window, not 300 ms into the settle that precedes it. Brian2's ``t`` opens at the start of integration, so the settle is added here — once, on the constant — rather than left for a modeller to add to every onset by hand and to leave out of one.
        """
        fraction = self._pulse_fraction(edge, edge_idx, rule_norm)
        pp = params(pulse_obj)
        key = safe_id(pulse_name)
        amp = pp.get("amplitude", (0.0, "nA"))
        delay = pp.get("delay", (0.0, "ms"))
        dur = pp.get("duration", (0.0, "ms"))
        pop["namespace"][f"amp_stim_{key}"] = amp
        pop["namespace"][f"delay_stim_{key}"] = shift_onset(delay, (transient_ms, "ms"))
        pop["namespace"][f"dur_stim_{key}"] = dur
        # Keyed by edge: independent draws, possibly different fractions.
        gate = ""
        if fraction is not None:
            mask = f"stim_mask_{key}_{edge_idx}"
            pop["masks"][mask] = float(fraction)
            gate = f"{mask} * "
        # Inline the per-edge weight and always append the term. A second edge from the same pulse onto this population shares the (identical) amp/delay/dur constants but adds its own window, so the two sum — rather than the second overwriting a shared ``w_stim`` and its byte-identical term being dropped as a duplicate, silently losing a weight.
        term = f"{gate}{weight} * amp_stim_{key} * int(t >= delay_stim_{key}) * int(t < delay_stim_{key} + dur_stim_{key})"
        pop["current_terms"].append(term)

    @staticmethod
    def _pulse_fraction(edge, edge_idx, rule_norm):
        """The stimulated fraction a current-pulse edge declares, or ``None`` for all-to-all."""
        if rule_norm in (None, "all_to_all"):
            return None
        if rule_norm != "random":
            raise NotImplementedError(
                f"Brian2 backend drives a current pulse over the whole target (all_to_all) "
                f"or a 'random' subset; edge {edge_idx} has connectivity {rule_norm!r}."
            )
        fraction = edge_parameter(edge, "connection_probability", None)
        if fraction is None:
            raise NotImplementedError(
                f"Edge {edge_idx}: a 'random' current-pulse edge needs a "
                f"'connection_probability' (the stimulated fraction) in `parameters`."
            )
        if not 0.0 < fraction <= 1.0:
            raise ValueError(
                f"Edge {edge_idx}: connection_probability is a fraction in (0, 1]; got {fraction} (15% is 0.15, not 15)."
            )
        return fraction

    def _add_conductance_synapse(self, populations, hubs, src_pop, tgt_pop, syn, prefix, weight, memo):
        """Reduce one all-to-all conductance synapse to gate + hub + current term.

        The gate lives on the *source* population (one per source pop and synapse dynamics, shared across all of that source's projections of this dynamics — e.g. an E pool's recurrent and long-range AMPA read the same pre-synaptic gate). The *target*-side terms (summed gate ``S``, weight, current) are keyed additionally by the source pop, so the same dynamics arriving at one pool from two different sources (recurrent + long-range) don't overwrite each other. *memo* holds the synapse's edge-independent reductions.
        """
        src = populations[src_pop]
        tgt = populations[tgt_pop]
        nml = nml_type(syn, "")
        sparams = params(syn)

        gate_prefix = prefix  # source-side (shared per source pop)
        cur_prefix = f"{src_pop}__{prefix}"  # target-side (per incoming source)

        def gconst(name):
            return f"{name}_{gate_prefix}"

        def cconst(name):
            return f"{name}_{cur_prefix}"

        if nml in EXP_ONE_TYPES:
            # Single-exponential conductance: dimensionless gate decays at tauDecay, a pre-synaptic spike adds 1, current is w * gbase * (erev - v) * S.
            gate = f"s_{gate_prefix}"
            summed_gate = gate
            src["gate_odes"][gate] = f"-{gate} / {gconst('tauDecay')}"
            src["gate_increments"].setdefault(gate, f"{gate} + 1")
            src["namespace"][gconst("tauDecay")] = sparams["tauDecay"]
            tgt["namespace"][cconst("gbase")] = sparams["gbase"]
            tgt["namespace"][cconst("erev")] = sparams["erev"]
            tgt["namespace"][cconst("w")] = (weight, "dimensionless")
            current = f"{cconst('w')} * {cconst('gbase')} * ({cconst('erev')} - {membrane_of(syn)}) * S_{cur_prefix}"
            summed_var = f"S_{cur_prefix}"
        else:
            r = self._reduce_custom(syn, sparams, gate_prefix, cur_prefix, memo)
            summed_gate = r["summed_gate"]
            src["gate_odes"].update(r["gate_odes"])
            for g, incr in r["increments"].items():
                src["gate_increments"].setdefault(g, incr)
            src["namespace"].update(r["gate_consts"])
            tgt["namespace"].update(r["current_consts"])
            tgt["namespace"][f"w_{cur_prefix}"] = (weight, "dimensionless")
            current = r["current"]
            summed_var = r["summed_var"]

        # Hub: sum the source's gate over the source population; link into the target.
        hub_name = f"hub_{src_pop}_{summed_gate}"
        field = f"Sig_{summed_gate}"
        hubs[hub_name] = {"source_pop": src_pop, "gate": summed_gate, "summed_var": field}
        tgt["linked"][summed_var] = (hub_name, field)
        tgt["current_terms"].append(current)

    def _reduce_custom(self, syn, sparams, gate_prefix, cur_prefix, memo):
        """Reduce a custom conductance synapse's declared dynamics to Brian2 form.

        Renames the pre-synaptic gate ODEs / spike increments with *gate_prefix* (they live on the source pop, shared across its projections of this dynamics) and the post-synaptic current with *cur_prefix* (keyed by source pop, so two sources of the same dynamics onto one target stay distinct). The current ``i`` has its derived variables inlined and, because an all-to-all conductance is delivered as a *population sum*, must be linear in the summed gate; that analysis depends on the synapse alone, so it runs once and is kept in *memo*. Returns the source gate ODEs/increments, the target current (gate replaced by the summed ``S`` and ``weight`` applied outside), the target linked-var name, and which constants belong to the gate vs current.
        """
        import sympy as sp

        if "summed" not in memo:
            memo["summed"] = summed_form(syn, sparams)
        form = memo["summed"]
        syms, g = form["syms"], form["gate"]
        # Gate side renames with gate_prefix; current side with cur_prefix.
        gate_rename = {syms[n]: sp.Symbol(f"{n}_{gate_prefix}") for n in list(syn.state_variables) + list(sparams)}
        gate_rename[syms[form["membrane"]]] = syms[form["membrane"]]

        # Gate ODEs + spike increments (source side); track referenced constant names.
        gate_odes, increments, gate_ref = {}, {}, set()

        def _record(expr):
            renamed = expr.subs(gate_rename)
            gate_ref.update(s.name for s in renamed.free_symbols)
            return render_expression(str(renamed), format="brian2")

        for n, expr in form["odes"].items():
            gate_odes[f"{n}_{gate_prefix}"] = _record(expr)
        for lhs, expr in form["affects"]:
            increments[f"{lhs}_{gate_prefix}"] = _record(expr)

        # Current side: params -> cur_prefix, the gate -> the summed target var S_{cur_prefix}.
        cur_rename = {syms[n]: sp.Symbol(f"{n}_{cur_prefix}") for n in sparams}
        cur_rename[syms[form["membrane"]]] = syms[form["membrane"]]
        cur_rename[syms[g]] = sp.Symbol(f"S_{cur_prefix}")
        current_expr = sp.Symbol(f"w_{cur_prefix}") * form["i"].subs(cur_rename)
        current = render_expression(str(current_expr), format="brian2")
        current_ref = {s.name for s in current_expr.free_symbols}

        gate_all = {f"{n}_{gate_prefix}": sparams[n] for n in sparams}
        cur_all = {f"{n}_{cur_prefix}": sparams[n] for n in sparams}
        return {
            "summed_gate": f"{g}_{gate_prefix}",
            "summed_var": f"S_{cur_prefix}",
            "gate_odes": gate_odes,
            "increments": increments,
            "current": current,
            "gate_consts": {k: v for k, v in gate_all.items() if k in gate_ref},
            "current_consts": {k: v for k, v in cur_all.items() if k in current_ref},
        }

    # --------------------------------------------------------------- sparse projections
    def _add_sparse_synapse(
        self, populations, synapses, probes, src_pop, tgt_pop, syn, prefix, weight, edge, edge_idx, rule_norm, memo
    ):
        """Emit one genuinely-sparse projection as a Brian2 ``Synapses``.

        Three synapse forms are lowered, chosen by the synapse's declared dynamics:

        * a **decaying conductance** (``expOneSynapse`` or a custom synapse whose current ``i`` is linear in a single pure-decay gate) — the delivered conductance decays on the *target* ``NeuronGroup`` and is incremented event-driven by ``on_pre``;
        * an **instantaneous (delta) PSC** — a synapse with no continuous current ``i`` whose spike event jumps the post-synaptic membrane ``v`` directly (current-based, no conductance and no synaptic time constant), e.g. the Mongillo/Amit-Brunel form.

        Short-term-plasticity state (u, x) lives on the synapse as ``(event-driven)`` variables, mutated in ``on_pre`` in the recipe's declared order, so any facilitation/depression convention is honoured per connection. ``all_to_all`` keeps the O(N) hub path.

        Each projection's Brian2 objects are named by ``(synapse, source, target)`` so the block-structured networks (several edges sharing one synapse dynamics between different sub-population pairs) never collide on a name, and they share the synapse's edge-independent reductions through *memo*.
        """
        tgt = populations[tgt_pop]
        nml = nml_type(syn, "")
        sparams = params(syn)
        gkey = f"{prefix}_from_{src_pop}_to_{tgt_pop}"
        gvar = f"gsyn_{gkey}"

        # Brian2 has no allow_self_connections, so autapses are excluded by condition.
        if rule_norm == "one_to_one":
            connect = {"j": "i"}  # source i -> target i
        else:  # random (fixed-probability Erdos-Renyi)
            p = edge_parameter(edge, "connection_probability", None)
            if p is None:
                raise NotImplementedError(
                    f"Edge {edge_idx}: connectivity 'random' needs a 'connection_probability' "
                    f"parameter in the edge's `parameters`."
                )
            connect = {"p": float(p)}
            if src_pop == tgt_pop and getattr(edge, "allow_self_connections", True) is False:
                connect["condition"] = "i != j"

        if nml in EXP_ONE_TYPES:
            # Static single-exponential conductance: decay on target, event-driven on_pre += weight.
            tgt["gate_odes"][gvar] = f"-{gvar} / tauDecay_{gvar}"
            tgt["namespace"][f"tauDecay_{gvar}"] = sparams["tauDecay"]
            tgt["namespace"][f"gbase_{gvar}"] = sparams["gbase"]
            tgt["namespace"][f"erev_{gvar}"] = sparams["erev"]
            tgt["current_terms"].append(f"gbase_{gvar} * (erev_{gvar} - {membrane_of(syn)}) * {gvar}")
            synapses.append(
                {
                    "name": f"syn_{gkey}",
                    "source": src_pop,
                    "target": tgt_pop,
                    "model": "",
                    "on_pre": f"{gvar}_post += {float(weight)}",
                    "connect": connect,
                    "namespace": {},
                    "init": {},
                }
            )
            return

        if "i" not in (syn.derived_variables):
            # Instantaneous (delta) PSC: the spike event jumps v_post directly; no conductance.
            r = self._reduce_delta_sparse(syn, sparams, float(weight), edge_idx, memo)
            synapses.append(
                {
                    "name": f"syn_{gkey}",
                    "source": src_pop,
                    "target": tgt_pop,
                    "model": r["model"],
                    "on_pre": r["on_pre"],
                    "connect": connect,
                    "namespace": r["syn_consts"],
                    "init": r["init"],
                }
            )
            self._maybe_add_probe(probes, populations, syn, src_pop, gkey, r)
            return

        # Custom conductance synapse (STP): decaying post-synaptic conductance + per-synapse u/x.
        r = self._reduce_custom_sparse(syn, sparams, gvar, float(weight), edge_idx, memo)
        tgt["gate_odes"][gvar] = r["decay"]
        tgt["namespace"].update(r["cur_consts"])
        tgt["current_terms"].append(r["current"])
        synapses.append(
            {
                "name": f"syn_{gkey}",
                "source": src_pop,
                "target": tgt_pop,
                "model": r["model"],
                "on_pre": r["on_pre"],
                "connect": connect,
                "namespace": r["syn_consts"],
                "init": r["init"],
            }
        )
        self._maybe_add_probe(probes, populations, syn, src_pop, gkey, r)

    def _maybe_add_probe(self, probes, populations, syn, src_pop, gkey, r):
        """Register an observation probe when the synapse declares recorded internal state.

        A synapse state variable with ``record: true`` (e.g. the STP ``u``/``x``) is monitored by a clock-driven, zero-delivery copy of the projection: a representative sample of the source population's neurons carry the same STP dynamics, driven by the same presynaptic spikes, so their ``u``/``x`` equal what the real (event-driven) synapses use — and, being clock-driven, are recordable as the continuous trace (an event-driven StateMonitor would freeze the value between spikes). The probe delivers nothing (its ``_post +=`` line is dropped), so the network's results are byte-identical; only the observation is added.
        """
        svs = syn.state_variables
        recorded = [n for n, sv in svs.items() if bool(getattr(sv, "record", False))]
        if not recorded:
            return
        # Only variables that live ON the synapse (an event-driven ODE in the reduced model) can be probed — a target-side gate (g) is a cell variable, not a synapse one.
        on_synapse = {ln.strip()[1:].split("/dt", 1)[0].strip() for ln in r["model"].splitlines() if "/dt" in ln}
        vars_ = [n for n in recorded if n in on_synapse]
        if not vars_:
            return
        # One probe per (source population, synapse dynamics): a source neuron's u/x is a property of its own spikes and STP params, identical across all its outgoing synapses, so several edges sharing a source + dynamics (the A->A/A->B/A->non-sel fan-out) need only one probe.
        sig = (src_pop, r["model"], tuple(sorted(r["syn_consts"].items())), tuple(vars_))
        if any(p.get("_sig") == sig for p in probes):
            return
        key = src_pop if src_pop not in {p["key"] for p in probes} else f"{src_pop}__{gkey}"
        probes.append(
            {
                "name": f"probe_{gkey}",
                "key": key,
                "source": src_pop,
                "vars": vars_,
                "model": r["model"].replace("(event-driven)", "(clock-driven)"),
                "on_pre": "\n".join(line for line in r["on_pre"].split("\n") if "_post +=" not in line),
                "namespace": r["syn_consts"],
                "init": r["init"],
                "sample_i": _sample_indices(populations[src_pop]["size"], _PROBE_SAMPLE),
                "record_dt_ms": _PROBE_RECORD_DT_MS,
                "_sig": sig,
            }
        )

    def _reduce_delta_sparse(self, syn, sparams, weight, edge_idx, memo):
        """Reduce an instantaneous (delta) PSC synapse to the sparse per-synapse Brian2 form.

        A delta synapse has no continuous current: an arriving spike jumps the post-synaptic membrane by an amount set in the spike event as ``v = v + <expr>`` (current-based, no conductance, no synaptic time constant — the Mongillo/Amit-Brunel form). The jump is delivered as ``v_post += weight * (<expr> - v) * mV`` (so ``weight`` is the PSP jump amplitude in mV, signed: negative for inhibitory projections). Any other event pieces act on the synapse's own short-term-plasticity variables (u, x), which live on the synapse as ``(event-driven)`` equations and are updated in the recipe's declared order — so facilitation-before-release is honoured and the delivered jump uses the updated u. Only the weight is the edge's own; the rest is reduced once per synapse and kept in *memo*.
        """
        if "delta" not in memo:
            memo["delta"] = delta_form(syn, sparams, edge_idx)
        form = memo["delta"]
        return {
            "model": form["model"],
            "on_pre": on_pre(form["steps"], lambda incr: f"{form['membrane']}_post += {weight} * ({incr}) * mV"),
            "syn_consts": dict(form["syn_consts"]),
            "init": dict(form["init"]),
        }

    def _reduce_custom_sparse(self, syn, sparams, gvar, weight, edge_idx, memo):
        """Reduce a custom conductance synapse to the sparse per-synapse Brian2 form.

        The single gate in the current ``i`` must be a PURE DECAYING conductance (``dg/dt = -g/tau``): it becomes the post-synaptic decaying variable ``gvar``, delivered by ``on_pre``. The remaining state variables (STP u, x) become per-synapse ``(event-driven)`` equations, mutated in ``on_pre``. The spike event's conductance increment is delivered as ``gvar_post += weight*(increment)``; its u/x updates run on the synapse, all emitted in the recipe's declared order so any facilitation/depression convention is honoured. Only ``gvar`` and the weight are the edge's own; the rest is reduced once per synapse and kept in *memo*.
        """
        import sympy as sp

        if "sparse" not in memo:
            memo["sparse"] = sparse_form(syn, sparams, edge_idx)
        form = memo["sparse"]
        syms = form["syms"]
        # Target-side renames (g -> gvar, params -> gvar-suffixed) for the decay ODE + current.
        cur_rename = {
            syms[form["gate"]]: sp.Symbol(gvar),
            syms[form["membrane"]]: syms[form["membrane"]],
            **{syms[p]: sp.Symbol(f"{p}_{gvar}") for p in sparams},
        }
        decay_expr = form["g_ode"].subs(cur_rename)
        current_expr = form["i"].subs(cur_rename)
        cur_ref = {s.name for s in current_expr.free_symbols} | {s.name for s in decay_expr.free_symbols}
        return {
            "decay": render_expression(str(decay_expr), format="brian2"),
            "current": render_expression(str(current_expr), format="brian2"),
            "cur_consts": {f"{p}_{gvar}": sparams[p] for p in sparams if f"{p}_{gvar}" in cur_ref},
            "model": form["model"],
            "on_pre": on_pre(form["steps"], lambda incr: f"{gvar}_post += {weight} * ({incr})"),
            "syn_consts": dict(form["syn_consts"]),
            "init": dict(form["init"]),
        }
