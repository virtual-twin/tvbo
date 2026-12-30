"""The models of a study: their families, how they differ, and the tables of their variables, parameters and events."""

import re

from tvbo.report.document.equations import (
    coupling_key,
    coupling_of,
    derivative_latex,
    equation_latex,
    equations_of,
    parse,
    targets,
    time_order,
)
from tvbo.report.document.tables import md_table, table_or_prose
from tvbo.report.document.values import (
    LISTED,
    PARAM_FLAGS,
    STATE_VAR_FLAGS,
    capital,
    clause,
    derived_unit_text,
    display_symbol,
    flag_text,
    format_number,
    initial_text,
    listed,
    meaning,
    metadata_text,
    name_items,
    scalar,
    setting_text,
    sourced_text,
    symbol_latex,
    unit_latex,
    unit_text,
    value_text,
)
from tvbo.specify.records import as_list, slot_of


def node_parameters(experiments):
    """``{parameter name: range text}`` for every parameter these experiments' networks set on their nodes.

    A parameter set region by region replaces the model's declared value in each region that sets it, and a region that sets none keeps the model's value; the span over every region is what ran. A value that is not a number (a per-mode list, a placeholder a sourced value replaces) is left out of the span.
    """
    values = {}
    for exp in experiments:
        nodes = as_list(slot_of(slot_of(exp, "network"), "nodes", None))
        model = dict(name_items(slot_of(slot_of(exp, "dynamics"), "parameters", None)))
        declared = {}
        for node in nodes:
            for name, p in name_items(slot_of(node, "parameters", None)):
                declared.setdefault(name, []).append(slot_of(p, "value", None))
        for name, node_values in declared.items():
            if len(node_values) < len(nodes) and name in model:
                node_values.append(slot_of(model[name], "value", None))
            for value in node_values:
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                values.setdefault(name, []).append(number)
    return {name: f"per region, {format_number(min(v))} to {format_number(max(v))}" for name, v in values.items()}


def coupling_prose(experiments, equations=None, reorder=False):
    """Each distinct coupling a family uses, rendered by the coupling's own report.

    ``Coupling.report`` already writes this block, so the study report calls it rather than carrying a second rendering of the same object that could drift from it. Its parameter table is suppressed: :func:`symbol_table` lists those symbols with the model's, where they are captioned and numbered, and most of them are the model's own. Its split into a pre- and a post-synaptic term is suppressed too, since the equation above holds both.

    Each coupling is named by the model inputs it feeds in these experiments, so its equation and the state equations that read it use one symbol, and printed as written unless *reorder* (:func:`equation_latex`). Pass the report's *equations* so the coupling equation is numbered into the same sequence as the state equations. Without it the coupling is the one display equation on the page a reader cannot cite — eleven of them across ten studies, and in every case the equation that joins the nodes into a network.
    """
    fed = {}
    for exp in experiments:
        for name, cpl in exp.couplings_by_input().items():
            fed.setdefault(coupling_key(cpl), {})[name] = None
    blocks = (
        cpl.report(
            parameters=False,
            decomposition=False,
            equations=equations,
            inputs=tuple(fed.get(coupling_key(cpl), ())),
            reorder=reorder,
        ).strip()
        for cpl in coupling_of(experiments)
    )
    return "\n\n".join(b for b in blocks if b)


def event_table(events, derivative_notation="dot", scope=None, shown_above=(), reorder=False):
    """Markdown table of a model's events (spike conditions, stimuli, resets).

    An event is part of the model's definition — a stimulus protocol is not decoration — so it belongs in the report beside the state equations. Its condition and effect are rendered symbolically like every other equation, parsed in *scope* — the owning model's, from `symbol_scope` — or in the builtin shadow when none is given.

    A continuous event may declare ``affect_negative``, a separate effect for the downcrossing; it gets its own column, which drops out for the usual case where one effect serves both crossings.

    An effect of several statements (``u = ...; v = ...``) is printed statement by statement, each with what it sets, and an event at set times names them in place of a condition.

    An event named in *shown_above* has its effect left out of its row, for a report that writes it as a display equation above the table (`event_equations`). Each expression is printed as written unless *reorder* (:func:`equation_latex`).
    """

    def _expr(obj, *names):
        for n in names:
            e = slot_of(obj, n)
            if e is None:
                continue
            rhs = slot_of(e, "rhs", e)
            if rhs in (None, ""):
                continue
            return ", ".join(_statement(part.strip()) for part in str(rhs).split(";") if part.strip())
        return ""

    def _statement(text):
        assigned, value = re.fullmatch(r"(?:(\w+)\s*=(?!=)\s*)?(.+)", text, re.S).groups()
        try:
            latex = equation_latex(parse(value, scope, reorder), derivative_notation, reorder=reorder)
            return rf"${symbol_latex(assigned)} \leftarrow {latex}$" if assigned else f"${latex}$"
        except Exception:
            return f"`{text}`"

    rows = []
    for name, ev in name_items(events):
        if str(name).startswith("_"):
            continue
        params = slot_of(ev, "parameters", None)
        rows.append(
            [
                f"`{name}`",
                str(slot_of(ev, "event_type", "") or ""),
                _expr(ev, "condition") or _preset_times(ev),
                "" if name in shown_above else _expr(ev, "equation", "effect", "affect"),
                _expr(ev, "affect_negative"),
                ", ".join(
                    f"{p} = {format_number(slot_of(v, 'value', ''))} {unit_text(slot_of(v, 'unit', None))}".rstrip()
                    for p, v in name_items(params)
                )
                if params
                else "",
                targets(ev),
                slot_of(ev, "description", "") or slot_of(ev, "label", "") or "",
            ]
        )
    return table_or_prose(
        ["Event", "Type", "Condition", "Effect", "Effect on downcrossing", "Parameters", "Applied to", "Description"], rows
    )


def state_variable_table(svars):
    """Markdown State-Variables table (empty columns dropped) from a name->obj map."""
    rows = [
        [
            f"${display_symbol(sv, name)}$",
            format_number(slot_of(sv, "initial_value", "")),
            unit_text(slot_of(sv, "unit")),
            f"{slot_of(sv, 'equation_type', 'differential')} (order {slot_of(sv, 'equation_order', 1)})",
            metadata_text(sv),
            flag_text(sv, STATE_VAR_FLAGS),
            slot_of(sv, "description", "") or slot_of(sv, "definition", "") or "",
        ]
        for name, sv in name_items(svars)
    ]
    return md_table(["Variable", "Initial value", "Unit", "Equation", "Domain / sampling", "Flags", "Description"], rows)


def param_table(collection, name_header="Parameter", symbolic=True, flags=None, derived=None):
    """Markdown table for any parameter-like collection, empty columns dropped.

    Renders the full column set (name, value, default, unit, domain/sampling, flags, description) and lets :func:`md_table` drop every column that is empty across all rows, so each collection shows only the columns that carry data.
    One builder serves model parameters, coupling terms, and the stimulation, integration, noise, and hyperparameter tables, instead of a hand-written table per section.

    Args:
        collection: A name->obj map or a list of parameter-like objects.
        name_header: Title of the first (name) column, e.g. ``Term``.
        symbolic: Render the name as inline-LaTeX ``$symbol$`` when true, else plain.
        flags: ``(attr, label)`` pairs for :func:`flag_text`; defaults to the standard parameter flags.
        derived: ``name -> unit`` the dimensional check *forced* rather than read, from :func:`derived_units`. Such a unit renders parenthesised, so a reader can tell what the model states from what its equations imply.
    """

    def _name(name, p):
        return f"${display_symbol(p, name)}$" if symbolic else str(name)

    rows = [
        [
            _name(name, p),
            sourced_text(p) or format_number(slot_of(p, "value", "")),
            format_number(slot_of(p, "default", "")),
            unit_text(slot_of(p, "unit")) or derived_unit_text(derived, name),
            metadata_text(p),
            flag_text(p, flags),
            slot_of(p, "description", "") or slot_of(p, "definition", "") or "",
        ]
        for name, p in name_items(collection)
    ]
    return md_table(
        [name_header, "Value", "Default", "Unit", "Domain / sampling", "Flags", "Description"],
        rows,
        aligns=["l", "r", "l", "l", "l", "l", "l"],
    )


def derived_units(verdicts):
    """Units the dimensional check *forced*, keyed by quantity name, as LaTeX.

    A quantity beside declared ones in a sum is not free: additive homogeneity fixes it exactly. That is worth showing — it is the difference between a model whose units are unstated and one whose units are unstatable — but it has to be shown as *derived*, never merged into what the model declares.
    """
    from tvbo.specify.units.check import quantity_name

    return {
        quantity_name(symbol): unit_latex(unit)
        for verdict in verdicts
        for symbol, unit in verdict.inferred.items()
        if unit is not None
    }


def unit_verdict_table(verdicts):
    """Markdown table of each equation's dimensional standing.

    Three-valued, because two of the three answers are not failures.
    `underdetermined` says the model does not declare enough to check, which is the honest answer for the 24 of 39 curated models that declare no units at all; reporting those as inconsistent would pressure invented declarations into the published record.
    """
    from tvbo.specify.units.check import CONSISTENT, INCONSISTENT

    labels = {CONSISTENT: "consistent", INCONSISTENT: "**inconsistent**"}
    rows = [
        [
            _inline(_verdict_symbol(verdict)),
            _inline(unit_latex(verdict.unit)),
            labels.get(verdict.status, verdict.status),
            verdict.detail,
        ]
        for verdict in verdicts
    ]
    return md_table(["Equation", "Unit", "Dimensional check", "Detail"], rows)


def _verdict_symbol(verdict):
    r"""The equation's left-hand side in the report's own notation.

    Built from the quantity's name rather than the SymPy left-hand side: the analysis view holds state variables as functions of `t`, and `\dot{y_0(t)}` says the same thing as `\dot{y_0}` twice.
    """
    from sympy import Derivative

    lhs = getattr(verdict.equation, "lhs", None)
    base = display_symbol(None, verdict.name)
    return derivative_latex(base, time_order(lhs)) if isinstance(lhs, Derivative) else base


def _inline(latex):
    """Wrap already-rendered LaTeX for inline display, or nothing."""
    return f"${latex}$" if latex else ""


def unit_verdicts(model, strictness="dimensional"):
    """Every equation's dimensional verdict, for the tables above.

    Resolved once per report: the check inlines every model function each time it runs, and both the verdict table and the derived-unit marking read it.
    """
    from tvbo.specify.units.check import check_units

    return check_units(model, strictness=strictness)


def parameter_table(params, derived=None):
    """Markdown model Parameters table (empty columns dropped) from a name->obj map."""
    return param_table(params, name_header="Parameter", derived=derived)


def _param_signature(p):
    """Everything that makes a parameter's *setting* distinct, for delta and merge tests.

    Value and defining expression alone are not enough: a re-tuned ``distribution``, ``domain``, per-node ``heterogeneous`` flag or ``used`` source changes what runs while leaving both unchanged. Koller2024's per-node inherent-frequency dispersion differs from its baseline in nothing else, and a value-only comparison reports the two models as identical — so the variant vanishes from the report rather than being described.
    """
    return (
        scalar(slot_of(p, "value", "")),
        str(slot_of(slot_of(p, "equation"), "rhs", "")),
        str(slot_of(p, "distribution", "")),
        str(slot_of(p, "domain", "")),
        bool(slot_of(p, "heterogeneous", False)),
        sourced_text(p),
    )


def model_delta(model, baseline):
    """Names of what *model* adds or changes relative to *baseline*.

    Compares two related models (e.g. a controlled variant against its uncontrolled base) and returns the subsets that are new or redefined, so a report can render only the **delta** instead of repeating every shared state variable, parameter, derived variable and coupling input.

    Returns a :class:`~types.SimpleNamespace` with:

    - ``eq_svars`` — state variables whose *equation* is new or changed (shown in *State Equations*).
    - ``new_svars`` — state variables absent from the baseline (shown in the
      *State Variables* table; a merely re-tuned equation is not a new variable).
    - ``dvars`` — derived variables that are new or redefined.
    - ``params`` — parameters that are new or whose value/equation changed.
    - ``coupling_inputs`` — coupling inputs absent from the baseline.
    - ``base_label`` — a human label for the baseline, for the "relative to" note.
    """
    from types import SimpleNamespace

    def _keyed(coll):
        return dict(name_items(coll))

    b_eqs, m_eqs = equations_of(baseline), equations_of(model)

    def _rhs(eqs, key):
        eq = eqs.get(key)
        return str(getattr(eq, "rhs", eq))

    _psig = _param_signature

    b_sv, m_sv = _keyed(slot_of(baseline, "state_variables", {})), _keyed(slot_of(model, "state_variables", {}))
    b_dv, m_dv = _keyed(slot_of(baseline, "derived_variables", {})), _keyed(slot_of(model, "derived_variables", {}))
    b_p, m_p = _keyed(slot_of(baseline, "parameters", {})), _keyed(slot_of(model, "parameters", {}))
    b_ci = set(_keyed(slot_of(baseline, "coupling_inputs", {})))

    return SimpleNamespace(
        eq_svars={k for k in m_sv if k not in b_sv or _rhs(m_eqs, k) != _rhs(b_eqs, k)},
        new_svars={k for k in m_sv if k not in b_sv},
        dvars={k for k in m_dv if k not in b_dv or _rhs(m_eqs, k) != _rhs(b_eqs, k)},
        params={k for k, p in m_p.items() if k not in b_p or _psig(p) != _psig(b_p[k])},
        coupling_inputs={k for k in _keyed(slot_of(model, "coupling_inputs", {})) if k not in b_ci},
        base_label=slot_of(baseline, "label", None) or slot_of(baseline, "name", "the base model"),
    )


def experiment_models(experiment):
    """Every distinct model an experiment integrates — one, or one per component.

    ``SimulationExperiment.dynamics`` carries the single model of a homogeneous network.
    A heterogeneous one leaves it unset and declares a model per node (Deco2014's spiking populations, Mongillo2008's pre/post pair) **and per edge** — the synapses a projection attaches as its ``dynamics`` or names as its ``coupling`` — either inline or by name into the network's own catalogue. Both are the system the experiment integrates: a report reading only the nodes renders a spiking model without a single synaptic equation, which for Deco2014 dropped the NMDA saturating-gate system (Eqs. 3-4) its Methods prose promises. A component can also be referenced by name from another component's parameters (a ``poissonFiringSynapse`` names the synapse it drives in ``synapse``/``spikeTarget``), and a component is made of others (``components``), so both are followed: the parts, and string parameter values that resolve in the catalogue, transitively, each name visited once so a reference cycle terminates.
    """
    single = slot_of(experiment, "dynamics")
    if single is not None:
        return [single]
    net = slot_of(experiment, "network") or slot_of(experiment, "connectivity")
    catalogue = dict(name_items(slot_of(net, "dynamics", None)))
    out, seen = [], set()

    def _resolve_standard_type(model):
        """A component whose equations live behind a standard `neuroml:` iri, made symbolic.

        Such a component (an ``expOneSynapse`` AMPA/GABA receptor) declares parameters only; rendered as-is its model card shows a symbol table with no mathematics. When the canonical LEMS dynamics of its type are indexed, return an enriched copy carrying them — state, current, spike affect — under the component's own name and parameters.
        """
        iri = str(slot_of(model, "iri", "") or "")
        if not iri.startswith("neuroml:"):
            return model
        if dict(name_items(slot_of(model, "state_variables", {}) or {})):
            return model
        from tvbo.generate.backends.neuroml.types import standard_type_dynamics
        from tvbo.specify import datamodel as dm

        spec = standard_type_dynamics(iri.split(":", 1)[1])
        if spec is None:
            return model
        return dm.Dynamics(
            name=slot_of(model, "name", None),
            label=slot_of(model, "label", None),
            description=slot_of(model, "description", None),
            iri=iri,
            parameters={str(k): p for k, p in name_items(slot_of(model, "parameters", {}) or {})},
            **spec,
        )

    def _add(model):
        if isinstance(model, str):
            model = catalogue.get(model)
        if model is None:
            return
        key = str(slot_of(model, "name", None) or slot_of(model, "label", None) or id(model))
        if key in seen:
            return
        seen.add(key)
        out.append(_resolve_standard_type(model))
        for _, part in name_items(slot_of(model, "components", None)):
            _add(part)
        for _, p in name_items(slot_of(model, "parameters", {}) or {}):
            ref = slot_of(p, "value", None)
            if isinstance(ref, str) and catalogue:
                _add(ref.lstrip("./"))

    for node in slot_of(net, "nodes", None) or []:
        _add(slot_of(node, "dynamics", None))
    for edge in slot_of(net, "edges", None) or []:
        _add(slot_of(edge, "dynamics", None))
        if isinstance(coupling := slot_of(edge, "coupling", None), str) and coupling in catalogue:
            _add(coupling)
    return out or list(catalogue.values())


def _model_signature(model):
    """What makes two models the same model, for collapsing repeats in a report."""
    eqs = equations_of(model)
    return (
        str(slot_of(model, "label", "") or slot_of(model, "name", "")),
        tuple(sorted((k, str(getattr(v, "rhs", v))) for k, v in (eqs or {}).items())),
        tuple(sorted((k, _param_signature(p)) for k, p in name_items(slot_of(model, "parameters", {})))),
    )


def model_families(experiments):
    """The experiments' models, grouped into families, each printed once.

    A **family** is one system: its first model is written out in full, and every later model in it contributes only its :func:`model_delta`, the way Jansen1995 §3.3 adds a flash stimulus by printing Eq. 18 alone instead of reprinting the six-equation column.
    Two models share a family when they span the same state variables, which also settles the case a delta cannot: a model that introduces the *entire* state is not a variant but a second system — Pang2023's mass model against its wave field, Koller2024's Jansen–Rit against its Kuramoto — and starts a family of its own, printed in full.

    Membership is tested by **subset-or-superset** of the family's first model, not by equality and not by mere overlap. Equality splits Jansen1995's delayed column off from the column it extends (it only adds ``z0``/``z1``); bare overlap goes wrong the other way and merges genuinely unrelated systems that happen to share auxiliary state — Pang2023's wave field and its BEI mass model both carry the four Balloon–Windkessel haemodynamic variables, and overlap presented the mass model, which the paper never even published, as a *variant* of the wave field.

    Returns one namespace per family, in the order the experiments declare them, with ``label``, ``base`` and ``variants`` (each a namespace of ``model``, ``experiments`` and, for a variant, its ``delta`` against the base, and the ``reference``, the earlier model of the family it differs from least, with that difference as ``change``), plus the family's own ``experiments`` and ``shared_parameters`` — the parameter names every member defines, which are the only ones an experiment table can compare without leaving holes.
    """
    from types import SimpleNamespace

    def _same_system(family, state, iri):
        """True when *state* extends or restricts the family's base rather than replacing it.

        A model with no state of its own (its equations live behind its ``iri``, the way a NeuroML ``expOneSynapse`` does) carries no span to compare, so it groups only with a base carrying the SAME NON-EMPTY ``iri`` — an empty set is a subset of every span, and without the gate every equationless synapse filed itself as a variant of whatever family happened to be declared first (Deco2014's AMPA and GABA receptors as "variants" of a Poisson background input). An absent ``iri`` is unknown identity, not shared identity, so two anonymous equationless components each start their own family rather than merging on the strength of both knowing nothing. Components of different types, or a component and a model of its own, are different systems whatever states they share: a facilitating synapse is no part of the rate model that also carries its $u$ and $x$.
        """
        if not family.base_state and not state:
            return bool(iri) and family.base_iri == iri
        if _component_type(family.base_iri) != _component_type(iri):
            return False
        if not family.base_state or not state:
            return False
        return state <= family.base_state or family.base_state <= state

    families = []
    for exp, model in ((e, m) for e in experiments for m in experiment_models(e)):
        state = frozenset(dict(name_items(slot_of(model, "state_variables", {}) or {})))
        iri = str(slot_of(model, "iri", "") or "")
        family = next((f for f in families if _same_system(f, state, iri)), None)
        if family is None:
            family = SimpleNamespace(base_state=state, base_iri=iri, models=[], experiments=[])
            families.append(family)
        # Once per experiment, not once per model: a heterogeneous experiment contributes several models to the same family — Deco2014's spiking columns declare a dozen — and appending per model gave its comparison table six rows for three experiments.
        if exp not in family.experiments:
            family.experiments.append(exp)
        signature = _model_signature(model)
        for entry in family.models:
            if entry.signature == signature:
                if exp not in entry.experiments:
                    entry.experiments.append(exp)
                break
        else:
            family.models.append(SimpleNamespace(model=model, signature=signature, experiments=[exp]))

    out = []
    for family in families:
        family.base = family.models[0]
        family.variants = family.models[1:]
        for entry in family.variants:
            entry.reference, entry.change = _model_reference(entry, family.models[: family.models.index(entry)])
        family.label = model_name(family.base.model)
        shared = None
        for entry in family.models:
            names = set(dict(name_items(slot_of(entry.model, "parameters", {}) or {})))
            shared = names if shared is None else (shared & names)
        family.shared_parameters = shared or set()
        out.append(family)
    return out


def symbol_table(model, swept=None, couplings=(), per_node=None, equations=None):
    """One dense glossary of what a model is set by: its parameters, derived parameters and its coupling's parameters. The states stand in :func:`state_table`.

    ``Symbol | Kind | Meaning | Value | Unit``, where every row fills every cell — a parameter contributes its value (or the range a sweep gives it), a derived parameter the reference to the equation that defines it. A derived parameter is an equation, so it is displayed as one, numbered, beside the model's other equations; set inside a cell its fractions shrink to script size and nothing can refer to it. Replaces the three separate tables (state variables, parameters, derived parameters), whose column sets do not overlap and which therefore cannot be merged without leaving most of the grid empty. Derived *variables* are deliberately absent: they are equations and appear as equations, so listing them here would print each one twice.

    A coupling's parameters land here too, rather than in a table of their own after the coupling block: they are symbols of the same system, and a coupling usually restates the model's. Jansen1995's sigmoid coupling declares $e_0$, $r$ and $v_0$ at exactly the model's values — a separate table repeated three rows the reader had already read. A coupling parameter that genuinely differs, or that the model does not declare, keeps its row and is marked as the coupling's.

    Args:
        model: The ``Dynamics`` to describe.
        swept: Optional ``{parameter name: range text}``, so a parameter an experiment sweeps shows the range it takes rather than a single value it never holds.
        couplings: Couplings whose parameters belong to the same system.
        per_node: Optional ``{parameter name: range text}`` from :func:`node_parameters`, so a parameter the network sets region by region shows that span rather than the model's value.
        equations: The report's :class:`Equations`, which holds the anchor of each derived parameter's equation; without it, or for a parameter it did not print, the cell says that the parameter is defined by an equation, and a derived parameter that states no equation shows its value.
    """
    swept = swept or {}
    per_node = per_node or {}
    rows = []
    for name, p in name_items(slot_of(model, "parameters", {})):
        flags = flag_text(p, PARAM_FLAGS)
        regional = name not in swept and not sourced_text(p) and name in per_node
        kind = (
            "parameter (swept)"
            if name in swept
            else "parameter (per region)"
            if regional
            else (f"parameter ({flags})" if flags else "parameter")
        )
        rows.append(
            [
                f"${display_symbol(p, name)}$",
                kind,
                meaning(p, name),
                value_text(p, per_node[name] if regional else swept.get(name)),
                unit_text(slot_of(p, "unit")),
            ]
        )
    for name, dp in name_items(slot_of(model, "derived_parameters", {})):
        cited = equations.ref(model, name) if equations is not None else ""
        rows.append(
            [
                f"${display_symbol(dp, name)}$",
                "derived",
                meaning(dp, name),
                cited or ("by its equation" if slot_of(dp, "equation") is not None else value_text(dp)),
                unit_text(slot_of(dp, "unit")),
            ]
        )
    declared = dict(name_items(slot_of(model, "parameters", {})))
    seen = set()
    for cpl in couplings:
        for name, p in name_items(slot_of(cpl, "parameters", {})):
            if name in seen or (name in declared and _param_signature(p) == _param_signature(declared[name])):
                continue
            seen.add(name)
            rows.append(
                [
                    f"${display_symbol(p, name)}$",
                    "coupling",
                    meaning(p, name),
                    value_text(p, swept.get(name)),
                    unit_text(slot_of(p, "unit")),
                ]
            )
    if not rows:
        return ""
    return table_or_prose(["Symbol", "Kind", "Meaning", "Value", "Unit"], rows, aligns=["l", "l", "l", "r", "l"])


def _preset_times(event) -> str:
    """The times at which an event with ``trigger_times`` happens, the first ones and their number where they are many."""
    times = [format_number(t) for t in as_list(slot_of(event, "trigger_times", None))]
    if len(times) > 2 * LISTED:
        return f"at {', '.join(times[:LISTED])}, ... ({len(times)} times)"
    return f"at {', '.join(times)}" if times else ""


def _component_type(iri) -> str:
    """The type of a component a model instantiates or extends (``neuroml:`` or ``extends:``), empty for a model that is none."""
    return iri if iri.startswith(("neuroml:", "extends:")) else ""


def state_table(model):
    """A model's state variables with the value each starts at: ``State | Meaning | Initial value | Unit | Role``, empty for a model without any."""
    rows = [
        [
            f"${display_symbol(sv, name)}$",
            meaning(sv, name),
            initial_text(sv),
            unit_text(slot_of(sv, "unit")),
            flag_text(sv, STATE_VAR_FLAGS),
        ]
        for name, sv in name_items(slot_of(model, "state_variables", {}))
    ]
    return (
        table_or_prose(["State", "Meaning", "Initial value", "Unit", "Role"], rows, aligns=["l", "l", "r", "l", "l"])
        if rows
        else ""
    )


def _model_reference(entry, earlier):
    """The one of the models *earlier* that the model *entry* differs from least, by its equations and then by its parameters, with that difference (:func:`model_delta`); the first of equals."""
    equations, parameters = map(dict, entry.signature[1:])
    states = {
        name for slot in ("state_variables", "derived_variables") for name, _ in name_items(slot_of(entry.model, slot, {}))
    }

    def distance(other):
        theirs, settings = map(dict, other.signature[1:])
        redefined = sum(equations.get(name) != theirs.get(name) for name in states)
        return redefined, sum(settings.get(name) != value for name, value in parameters.items())

    closest = min(earlier, key=distance)
    return closest, model_delta(entry.model, closest.model)


def model_changes(experiment, families) -> list:
    """What the models of *experiment* are, for each that is not the main one of its family (:func:`model_families`): one ``(family, variant)`` per variant it uses, with *first* the experiment that states the variant, the first in declaration order to use it."""
    return [(f, v) for f in families for v in f.variants if experiment in v.experiments]


def model_name(model) -> str:
    """What a report calls *model*: its label, else its name."""
    return str(slot_of(model, "label", None) or slot_of(model, "name", None) or "Model")


def models_reused(experiment, families) -> str:
    """The models of *experiment* that an earlier experiment states, as one sentence per such experiment: ``The models A and B of Experiment 7.``, or ``That of Experiment 7.`` where *experiment* has one model; empty where it states all its own."""
    by_source = {}
    for _, variant in model_changes(experiment, families):
        first = variant.experiments[0]
        if first is not experiment:
            by_source.setdefault(slot_of(first, "id", ""), []).append(model_name(variant.model))
    if len(experiment_models(experiment)) == 1:
        return "".join(f"That of Experiment {first}." for first in by_source)
    return " ".join(
        f"The model{'s' if len(names) > 1 else ''} {listed(names)} of Experiment {first}."
        for first, names in by_source.items()
    )


def model_source(experiment, family, variant, where="") -> str:
    """The model a *variant* that *experiment* states is described from: the main one of its *family*, followed by *where* it is described, or the closest one of an earlier experiment; with the variant's own name first where the experiment has several models."""
    several = len(experiment_models(experiment)) > 1
    if variant.reference is family.base:
        source = f"{family.label}{where}"
    else:
        name = model_name(variant.reference.model) if several else "that"
        source = f"{name} of Experiment {slot_of(variant.reference.experiments[0], 'id', '')}"
    own = model_name(variant.model)
    text = f"{own}: {source}" if several and own != model_name(variant.reference.model) else source
    return capital(text)


def changed_parameters(variant) -> str:
    """The parameters *variant*, an entry of a family's ``variants``, sets otherwise than the model it is described from (its ``reference``), as text; one that model lacks is explained."""
    params = dict(name_items(slot_of(variant.model, "parameters", {})))
    known = dict(name_items(slot_of(variant.reference.model, "parameters", {})))

    def stated(name):
        p = params[name]
        explained = "" if name in known else meaning(p, name).strip().rstrip(".")
        setting = setting_text(p, name)
        return setting + (f" ({clause(explained)})" if explained else "")

    return ", ".join(stated(name) for name in sorted(variant.change.params))
