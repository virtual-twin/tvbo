"""The experiments of a study: their settings, sweeps and observations."""

import re
from typing import NamedTuple

from tvbo.report.document.equations import _source_text
from tvbo.report.document.tables import table_or_prose
from tvbo.report.document.values import (
    _id_text,
    _reference_text,
    _source_name,
    _speed_text,
    _symbol_latex,
    _told_by_span,
    _value_text,
    name_items,
    present,
    range_text,
    time_text,
)
from tvbo.specify.elaboration.connections import delay_declaration
from tvbo.specify.records import as_list, slot_of


def study_sweeps(experiments):
    """Every parameter any of these experiments sweeps, mapped to its range.

    A parameter one experiment sweeps is not well described by the single value another happens to hold it at, so the symbol table shows the range instead.
    """
    merged = {}
    for exp in experiments:
        merged.update({k: v for k, v in sweep_axes(exp).items() if v})
    return merged


def _axis_range(axis):
    """An exploration axis's extent, whether it lists values, bounds a domain, reads them from another result, or builds them.

    An axis whose values come from a ``builder`` or a referenced array (``values``) has no list to print and no domain to bound; naming the builder or the reference read is the only honest extent, and saying nothing left the sentence reading "sweeping $ppb$ over , $f_ibf$ over ,".
    """
    if present(slot_of(axis, "explored_values")):
        return range_text(axis)
    text = range_text(slot_of(axis, "domain"))
    if text:
        return text
    values = slot_of(axis, "values", None)
    if present(values):
        output = slot_of(values, "output")
        return f"output `{output}` of {_source_name(values)}" if present(output) else f"the values of {_source_name(values)}"
    builder = slot_of(axis, "builder", None)
    if present(builder):
        name = slot_of(builder, "name", None) or slot_of(slot_of(builder, "callable", None), "name", None)
        return f"values built by `{name}`" if name else "built values"
    return ""


def sweep_axes(experiment):
    """``{axis name: range text}`` for every parameter an experiment explores.

    Axis names are scoped (``network.G``, ``execution.random_seed``); an axis over a model parameter, however its path spells it, is keyed by the parameter's bare name, which is what lets a swept parameter show its *range* in the symbol and experiment tables instead of a single value it never actually holds.

    Reads ``space``, which is what an exploration sweeps. ``parameters`` is the exploration's own hyper-parameters — tolerances, sampler settings — and reading those returned nothing for every curated recipe, so no report ever showed a range; where an exploration did declare one, its domain would have been printed as if it were swept.

    ``explorations`` is keyed by name, so iterate the values: iterating the mapping walks the keys, and a string has no slots, which is the other half of why this was empty.
    """
    from tvbo.run.cells import slots_written

    def swept(path):
        match slots_written(experiment, path):
            case [("dynamics", "parameters", name, "value")]:
                return name
            case _:
                return path

    return {
        swept(str(slot_of(axis, "parameter", None) or name)): _axis_range(axis)
        for exploration in as_list(slot_of(experiment, "explorations", None))
        for name, axis in name_items(slot_of(exploration, "space", None))
    }


def _integration_unit(integ):
    """The integrator's time unit, from whichever slot the recipe declared.

    `Integrator` carries both `unit` and `time_unit`, and a recipe spelling the latter `time_scale` has it folded onto the canonical slot at construction, so the alias is never what is read here. An explicit `unit` still wins. Everything else defers to :func:`tvbo.specify.units.time_unit_of`, which is the one place the `ms` fallback is stated now that the schema deliberately carries no default — reading the slots directly returns `None` for the common recipe that declares neither, and the caller then prints seconds for a millisecond clock.
    """
    from tvbo.specify.units import time_unit_of

    return slot_of(integ, "unit", None) or time_unit_of(integ)


def _edge_delay_text(net, unit=None):
    """The delays an explicit network declares on its own edges.

    A connectome states one conduction speed and derives delays from distance; a small circuit states the delay on the edge itself, and there the delay is what the backend integrates. Reading only the speed left the comparison table blank for exactly the studies whose experiments differ in nothing else -- eleven corticothalamic sweeps separated solely by their edge delay came out as eleven identical rows.

    The edges are read only where they are the source the run integrates (`Network.delay_source`, for a network that can be asked), so a distance stated beside a delay delays nothing and the table does not report it.

    Read through :func:`tvbo.specify.elaboration.connections.edge_param`, the one reader every backend goes through, so the recipe may spell the delay as an ``Edge`` slot or as a ``parameters:`` entry and the table says the same thing either way.
    """
    from tvbo.specify.elaboration.connections import edge_param

    source = getattr(net, "delay_source", None)
    if callable(source) and source() != "edges":
        return ""
    edges = slot_of(net, "edges", None) or []
    delays = sorted({float(d) for d in (edge_param(e, "delay") for e in edges) if d is not None})
    if not delays:
        return ""
    if len(delays) == 1:
        return time_text(delays[0], unit)
    return f"{time_text(delays[0], unit)}-{time_text(delays[-1], unit)}"


def _delay_text(net, unit=None):
    """The delays a run integrates, as a table cell: the per-edge delays (`_edge_delay_text`), else the conduction speed, and for a network that declares its delays (`Network.delay_declaration`) the declaration. A ``delay`` layer is what runs whatever the speed says, so it stands alone; a transform on ``delay`` rewrites what the edges or the speed give, so it follows them."""
    derived = _edge_delay_text(net, unit) or _speed_text(slot_of(net, "conduction_speed"))
    declared = delay_declaration(net)
    if declared is None:
        return derived
    return declared if net.delay_source() == "layer" else f"{derived}, then {declared}"


def _run_frame(experiment):
    """``(network, integrator, time unit, node count)`` of an experiment, the frame both its table row and its settings sentence describe.

    The node count is the declared ``number_of_nodes`` or ``number_of_regions``, else the length of an explicit ``nodes`` list, else None.
    """
    net, integ = (slot_of(experiment, "network") or slot_of(experiment, "connectivity")), slot_of(experiment, "integration")
    nodes = slot_of(net, "number_of_nodes", None) or slot_of(net, "number_of_regions", None)
    if nodes is None and present(slot_of(net, "nodes", None)):
        nodes = len(slot_of(net, "nodes"))
    return net, integ, _integration_unit(integ), nodes


def experiment_facts(experiment, shared_parameters=(), told=None):
    """Ordered ``{column: cell}`` of everything an experiment can differ from its siblings in.

    Spans the model parameters the family shares, the network, the integrator and the sweep — because the differences that matter are rarely all of one kind: Jansen1995's seven experiments differ in node count, delay and duration and in **not one** model parameter, so a parameters-only comparison would come out blank.

    Only parameters *every* member of the family defines are included. A parameter a variant introduces has no counterpart in the base and would leave a hole in the column, which is the one thing a merged table must not do; the variant's own delta describes it instead.

    A cell that gives only the count and span of a long list reads alike for different lists, so a caller that compares cells passes a *told* mapping, which receives every number of such a list under its column.
    """
    net, integ, unit, nodes = _run_frame(experiment)
    swept = sweep_axes(experiment)
    facts = {"Exp": str(slot_of(experiment, "id", "")), "Fig": _reference_text(experiment)}
    facts["Nodes"] = "" if nodes is None else str(nodes)
    facts["Delays"] = _delay_text(net, unit)
    facts["Method"] = str(slot_of(integ, "method", "") or "")
    facts["$\\Delta t$"] = time_text(slot_of(integ, "step_size", None), unit)
    facts["Duration"] = time_text(slot_of(integ, "duration", None), unit)
    facts["Transient"] = time_text(slot_of(integ, "transient_time", None), unit)

    params = dict(name_items(slot_of(slot_of(experiment, "dynamics"), "parameters", {})))
    for name in sorted(shared_parameters):
        column, value = f"${_symbol_latex(name)}$", slot_of(params.get(name), "value")
        facts[column] = _value_text(params[name], swept.get(name)) if name in params else ""
        if told is not None and name not in swept and _told_by_span(value):
            told[column] = tuple(value)
    for axis, extent in swept.items():
        if axis in params:
            continue
        facts[f"${_symbol_latex(axis.split('.')[-1])}$"] = extent
    facts["Part"] = str(slot_of(experiment, "part", "") or "main")
    return facts


def experiment_table(experiments, shared_parameters=(), orient="auto", caption_only_varying=True):
    """One table comparing a family's experiments, carrying only what actually varies.

    Every quantity constant across the experiments is dropped: it is stated once in the symbol table or the settings sentence, and repeating it down a column says nothing. When nothing varies (a single experiment, or several that agree), there is no table.

    Orientation is chosen to keep the table narrow, because columns are the axis that cannot be paged: whichever of the two axes is shorter becomes the columns, ties going to experiments-as-rows (the conventional study-design layout). Pass ``orient`` as ``"rows"`` or ``"columns"`` — meaning where the *experiments* go — to pin it, so a study's Methods keeps its shape when a seventh experiment lands.
    """
    lists = [{} for _ in experiments]
    facts = [experiment_facts(exp, shared_parameters, told) for exp, told in zip(experiments, lists, strict=True)]
    if not facts:
        return ""
    keys = list(facts[0])
    if caption_only_varying:
        settings = {k: {(f.get(k, ""), told.get(k)) for f, told in zip(facts, lists, strict=True)} for k in keys}
        keys = [k for k in keys if k == "Exp" or len(settings[k]) > 1]
    if len(keys) < 2:
        return ""
    if orient == "auto":
        orient = "rows" if len(facts) >= len(keys) - 1 else "columns"
    if orient == "rows":
        return table_or_prose(keys, [[f.get(k, "") for k in keys] for f in facts])
    head = [keys[0]] + [f.get(keys[0], "") for f in facts]
    return table_or_prose(head, [[k] + [f.get(k, "") for f in facts] for k in keys[1:]])


def experiment_title(experiment):
    """An experiment's heading text, without the id the heading already carries.

    Recipes commonly open a label with the experiment's own number, so the heading came out as "Experiment 30: Exp 30 — FIC+EIB tuning". Six of Schirner2023's ten read that way. Stripping the prefix also drops the dash the recipe used to attach it.
    """
    label = str(slot_of(experiment, "label", "") or "").strip()
    ident = re.escape(str(slot_of(experiment, "id", "")))
    stripped = re.sub(rf"^(?:exp(?:eriment)?\.?\s*){ident}\b\s*[-–—:.]*\s*", "", label, flags=re.IGNORECASE)
    return stripped or label or "simulation"


def settings_sentence(experiment):
    """The factual half of an experiment's paragraph, composed from what it declares.

    Solver, step, duration, transient, network size and swept range are stated here so a recipe's authored ``description:`` never has to restate them — the numbers a description repeats are the numbers that go stale when the recipe changes. What the description says about *why* an experiment exists is left untouched.
    """
    _, integ, unit, nodes = _run_frame(experiment)
    clauses = []
    if nodes:
        clauses.append(f"{nodes} node" + ("s" if int(nodes) != 1 else ""))
    if slot_of(integ, "method", None):
        step = time_text(slot_of(integ, "step_size", None), unit)
        clauses.append(f"{slot_of(integ, 'method')} at $\\Delta t$ = {step}" if step else str(slot_of(integ, "method")))
    if slot_of(integ, "duration", None) is not None:
        clauses.append(f"run for {time_text(slot_of(integ, 'duration'), unit)}")
    if slot_of(integ, "transient_time", None):
        clauses.append(f"the first {time_text(slot_of(integ, 'transient_time'), unit)} discarded")
    swept = sweep_axes(experiment)
    if swept:
        clauses.append(
            "sweeping "
            + ", ".join(f"${_symbol_latex(a.split('.')[-1])}$" + (f" over {r}" if r else "") for a, r in swept.items())
        )
    if not clauses:
        return ""
    sentence = ", ".join(clauses) + "."
    return sentence[:1].upper() + sentence[1:]


_SAMPLING_SLOTS = (
    ("period", "period"),
    ("downsample_period", "downsample"),
    ("aggregation", "aggregation"),
    ("imaging_modality", "modality"),
    ("time_unit", "scale"),
    ("voi", "VOI"),
    ("skip_t", "skip"),
    ("tail_samples", "tail"),
    ("window_size", "window"),
)


def step_name(call):
    """What a function call — a pipeline step, a loss, an observable — is called, or ``None`` when nothing names it.

    A call is named by what the recipe *calls* it, its ``name`` or ``label``; a call that declares neither is named by what it runs (:func:`step_function`): the function, callable or class it dispatches to, or the expression it evaluates.
    """
    name = slot_of(call, "name") or slot_of(call, "label")
    return str(name) if name else step_function(call)


def step_function(call):
    """What a function call runs — the function, callable or class it dispatches to, or the expression it evaluates — or ``None`` when it names none, for a table column that says how a step is computed rather than what the recipe calls it (:func:`step_name`)."""
    function = (
        slot_of(call, "function")
        or slot_of(slot_of(call, "callable"), "name")
        or slot_of(slot_of(call, "class_call"), "name")
        or slot_of(slot_of(call, "equation"), "rhs")
    )
    return str(function) if function else None


def pipeline_text(pipeline):
    """A pipeline as arrow-separated step names, as :func:`step_name` reads them, with ``?`` for a step nothing names."""
    return " → ".join(step_name(s) or "?" for s in as_list(pipeline or None))


def _observation_row(name, obs, observed_names):
    """One observation's cells, primary or derived — the two differ only in *Source*.

    Sampling arrives as ``(label, value)`` pairs rather than joined text so the table can drop the ones every observation shares.
    """
    names = [str(slot_of(s, "name", None) or s) for s in as_list(slot_of(obs, "source", None) or None)]
    derived = any(n in observed_names for n in names)
    sampling = tuple(
        (label, str(slot_of(obs, attr))) for attr, label in _SAMPLING_SLOTS if slot_of(obs, attr, None) is not None
    )
    return (
        str(slot_of(obs, "label", None) or name),
        ", ".join(names) if derived else _source_text(names),
        sampling,
        pipeline_text(slot_of(obs, "pipeline", [])),
        str(slot_of(obs, "description", "") or ""),
    )


class Observations(NamedTuple):
    """What a study records: the grid, the settings it shares, and its long-form notes."""

    table: str
    shared: str
    notes: str


def observation_table(experiments):
    """Everything the study records, as one table plus the prose the table cannot hold.

    Primary and derived observations share a column set — a derived one names source observations where a primary one names a state expression — so they merge into one table rather than two half-empty ones. Identical observations collapse onto a single row listing the experiments that declare them, which is where the real duplication sits: a ten-experiment study usually records the same two things ten times.

    Three things keep the grid dense, measured across the studies that have the widest ones (Deco2014's 29 observations, Schirner2023's 34):

    - **Shared settings are lifted out.** A sampling setting every observation agrees on is stated once instead of per row. The one that matters is ``time_unit``: a study declares its clock once, so the same value repeated on every one of those 63 rows said nothing that the line above the table could not.
    - **Sampling and pipeline are one column.** Each was under half full and they are complementary: both answer *how the raw state becomes the reported quantity*.
      Apart they left a 34 %-empty grid; merged, ``Reduction`` fills 66–91 %.
    - **Descriptions become prose.** They are paragraphs — the Balloon–Windkessel note runs to four lines — in a column filled by 12 % of Schirner2023's rows. As a cell they widen the table for everyone; below it they read as text.
    """
    rows = {}
    for exp in experiments:
        observations = slot_of(exp, "observations", None) or {}
        observed = set(dict(name_items(observations)))
        for name, obs in name_items(observations):
            cells = _observation_row(name, obs, observed)
            rows.setdefault(cells, []).append(str(slot_of(exp, "id", "")))
    if not rows:
        return Observations("", "", "")

    per_row = [dict(cells[2]) for cells in rows]
    shared = {k: v for k, v in per_row[0].items() if all(r.get(k) == v for r in per_row)}

    def _reduction(cells):
        return "; ".join(part for part in (", ".join(f"{k}={v}" for k, v in cells[2] if k not in shared), cells[3]) if part)

    table = table_or_prose(
        ["Observation", "Experiments", "Source", "Reduction"],
        [[cells[0], _id_text(ids), cells[1], _reduction(cells)] for cells, ids in rows.items()],
    )
    notes = "\n\n".join(f"**{cells[0]}.** {cells[4]}" for cells in rows if cells[4])
    return Observations(table, ", ".join(f"{k} = {v}" for k, v in shared.items()), notes)
