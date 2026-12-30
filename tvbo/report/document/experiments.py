"""The experiments of a study: their settings, sweeps and observations."""

import re
from typing import NamedTuple

from tvbo.report.document.equations import coupling_of, source_text
from tvbo.report.document.models import experiment_models
from tvbo.report.document.tables import table_or_prose
from tvbo.report.document.values import (
    capital,
    clause,
    display_symbol,
    format_number,
    id_text,
    listed,
    meaning,
    name_items,
    plural,
    present,
    range_text,
    reference_text,
    sentence,
    setting_text,
    source_name,
    speed_text,
    symbol_latex,
    time_text,
    told_by_span,
    value_text,
)
from tvbo.specify.elaboration.connections import connections_delayed
from tvbo.specify.elaboration.nodes import node_dynamics_name
from tvbo.specify.elaboration.noise import noise_processes, noise_sigmas
from tvbo.specify.records import as_list, slot_of

_SAMPLING_PHRASES = {
    "period": lambda value, unit: f"one sample per {time_text(float(value), unit)}",
    "downsample": lambda value, unit: f"downsampled to one sample per {time_text(float(value), unit)}",
    "aggregation": lambda value, unit: f"{value} over time",
    "modality": lambda value, unit: f"as a {value} signal",
}


class _ObservationRow(NamedTuple):
    """What the recipe says about one observation, as text; `read` is the model expression a primary one reads, and `sampling` stays ``(label, value)`` pairs so that the table can drop those every observation shares."""

    label: str
    source: str
    read: str
    sampling: tuple[tuple[str, str], ...]
    steps: str
    description: str


def study_sweeps(experiments):
    """The parameters that every one of *experiments* sweeps, mapped to the range the last gives them.

    Such a parameter never holds the model's value, so the symbol table shows the range. One that only some of them sweep keeps its value there, and the settings of those experiments give the range.
    """
    ranges = [{k: v for k, v in sweep_axes(exp).items() if v} for exp in experiments]
    return {k: v for k, v in ranges[-1].items() if all(k in r for r in ranges)} if ranges else {}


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
        return f"output `{output}` of {source_name(values)}" if present(output) else f"the values of {source_name(values)}"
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
    return {
        _axis_name(experiment, name, axis): _axis_range(axis)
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

    The edges are read only where they are the source the run integrates (`Network.delay_source`), so a distance stated beside a delay delays nothing and the table does not report it.

    Read through :func:`tvbo.specify.elaboration.connections.edge_param`, the one reader every backend goes through, so the recipe may spell the delay as an ``Edge`` slot or as a ``parameters:`` entry and the table says the same thing either way.
    """
    from tvbo.specify.elaboration.connections import edge_param

    if net.delay_source() != "edges":
        return ""
    delays = sorted({float(d) for d in (edge_param(e, "delay") for e in net.edges or []) if d is not None})
    if not delays:
        return ""
    if len(delays) == 1:
        return time_text(delays[0], unit)
    return f"{time_text(delays[0], unit)}-{time_text(delays[-1], unit)}"


def _delay_text(net, unit=None):
    """The delays a run integrates, as a table cell: the per-edge delays (`_edge_delay_text`), else the conduction speed, and for a network that declares its delays (`Network.delay_declaration`) the declaration. A ``delay`` layer is what runs whatever the speed says, so it stands alone; a transform on ``delay`` rewrites what the edges or the speed give, so it follows them."""
    derived = _edge_delay_text(net, unit) or speed_text(slot_of(net, "conduction_speed"))
    declared = net.delay_declaration()
    if declared is None:
        return derived
    return declared if net.delay_source() == "layer" else f"{derived}, then {declared}"


def _run_frame(experiment):
    """``(network, integrator, time unit, node count)`` of an experiment, the frame both its table row and its settings sentence describe.

    The node count is the declared ``number_of_nodes``, else the length of an explicit ``nodes`` list, else None.
    """
    net, integ = (slot_of(experiment, "network") or slot_of(experiment, "connectivity")), slot_of(experiment, "integration")
    nodes = slot_of(net, "number_of_nodes", None)
    if nodes is None and present(slot_of(net, "nodes", None)):
        nodes = len(slot_of(net, "nodes"))
    return net, integ, _integration_unit(integ), nodes


def _stepping(experiment) -> tuple:
    """``(method, step size)`` the run of an experiment steps by, None for one it does not state: those of the solver of its spatial model (``field_dynamics``), whose run reads no other, else those of its ``integration``."""
    field = slot_of(experiment, "field_dynamics", None)
    solver = slot_of(experiment, "integration") if field is None else slot_of(field, "solver")
    return slot_of(solver, "method", None), slot_of(solver, "step_size", None)


def experiment_facts(experiment, shared_parameters=(), told=None):
    """Ordered ``{column: cell}`` of everything an experiment can differ from its siblings in.

    Spans the model parameters the family shares, the network, the integrator and the sweep — because the differences that matter are rarely all of one kind: Jansen1995's seven experiments differ in node count, delay and duration and in **not one** model parameter, so a parameters-only comparison would come out blank.

    Only parameters *every* member of the family defines are included. A parameter a variant introduces has no counterpart in the base and would leave a hole in the column, which is the one thing a merged table must not do; the variant's own delta describes it instead.

    A cell that gives only the count and span of a long list reads alike for different lists, so a caller that compares cells passes a *told* mapping, which receives every number of such a list under its column.
    """
    net, integ, unit, nodes = _run_frame(experiment)
    swept = sweep_axes(experiment)
    facts = {"Exp": str(slot_of(experiment, "id", "")), "Fig": reference_text(experiment)}
    facts["Nodes"] = "" if nodes is None else str(nodes)
    facts["Delays"] = _delay_text(net, unit)
    continued = bool(as_list(slot_of(experiment, "continuations", None)))
    method, step = _stepping(experiment)
    facts["Method"] = "continuation" if continued else str(method or "")
    times = {
        "$\\Delta t$": step,
        "Duration": slot_of(integ, "duration", None),
        "Transient": slot_of(integ, "transient_time", None),
    }
    for column, time in times.items():
        facts[column] = "" if continued else time_text(time, unit)

    params = dict(name_items(slot_of(slot_of(experiment, "dynamics"), "parameters", {})))
    for name in sorted(shared_parameters):
        column, value = f"${symbol_latex(name)}$", slot_of(params.get(name), "value")
        facts[column] = value_text(params[name], swept.get(name)) if name in params else ""
        if told is not None and name not in swept and told_by_span(value):
            told[column] = tuple(value)
    for axis, extent in swept.items():
        if axis in params:
            continue
        facts[f"${symbol_latex(axis.split('.')[-1])}$"] = extent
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


def settings_sentence(experiment, shared=None):
    """The factual half of an experiment's paragraph, composed from what it declares, less what *shared* (:func:`shared_settings`) already states for it.

    Solver, step, duration, transient, network size and swept range are stated here so a recipe's authored ``description:`` never has to restate them — the numbers a description repeats are the numbers that go stale when the recipe changes. What the description says about *why* an experiment exists is left untouched. A shared setting the experiment lacks is told as absent, but for a count of nodes it does not declare and a coupling whose parameters its sweep moves or its model repeats.
    """
    shared = shared or {}
    own = _setting_clauses(experiment)
    untold = {"nodes"} | ({"coupling"} if _run_frame(experiment)[3] != 1 and coupling_of([experiment]) else set())
    missing = [f"no {key}" for key in shared if key not in own and key not in untold]
    return sentence(", ".join([told for key, told in own.items() if shared.get(key) != told] + missing))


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
    """The row of one observation, primary or derived from those in *observed_names*."""
    names = [str(slot_of(s, "name", None) or s) for s in as_list(slot_of(obs, "source", None) or None)]
    derived = any(n in observed_names for n in names)
    source = ", ".join(names) if derived else source_text(names)
    return _ObservationRow(
        label=str(slot_of(obs, "label", None) or name),
        source=source,
        read="" if derived or "`" in source else source,
        sampling=tuple(
            (label, str(slot_of(obs, attr))) for attr, label in _SAMPLING_SLOTS if slot_of(obs, attr, None) is not None
        ),
        steps=pipeline_text(slot_of(obs, "pipeline", [])),
        description=str(slot_of(obs, "description", "") or "").strip(),
    )


class Observations(NamedTuple):
    """What a study records: the table and the settings all its rows share."""

    table: str
    shared: str


def observation_table(experiments, known=()):
    """Everything the study records, one row per way of obtaining it: ``Quantity | Experiments | How it is obtained``.

    Primary and derived observations share the table. Observations obtained the same way in the same experiments share a row, so a quantity recorded in four frequency bands is described once. A row reads as the recipe describes it, with the expression a primary observation reads and its sampling; one without a description names its source and the steps of its pipeline. A sampling setting every observation agrees on is told once, in `shared`. What the experiments *known*, described elsewhere, record as well is left out.
    """
    declared: dict[tuple, list[str]] = {}
    told = set()
    for exp in [*known, *experiments]:
        observations = slot_of(exp, "observations", None) or {}
        observed, unit = set(dict(name_items(observations))), _run_frame(exp)[2]
        for name, obs in name_items(observations):
            recorded = (_observation_row(name, obs, observed), unit)
            if any(exp is other for other in known):
                told.add(recorded)
            elif recorded not in told:
                declared.setdefault(recorded, []).append(str(slot_of(exp, "id", "")))
    if not declared:
        return Observations("", "")

    samplings = [dict(row.sampling) for row, _ in declared]
    shared = {k: v for k, v in samplings[0].items() if all(sampling.get(k) == v for sampling in samplings)}

    def obtained(row, unit):
        unit = dict(row.sampling).get("scale", unit)
        sampling = [
            _SAMPLING_PHRASES[k](v, unit) if k in _SAMPLING_PHRASES else f"{k} = {v}"
            for k, v in row.sampling
            if k not in shared
        ]
        if not row.description:
            return "; ".join(filter(None, [row.source, *sampling, row.steps]))
        facts = "; ".join([*([f"from {row.read}"] if row.read else []), *sampling])
        return f"{row.description} ({capital(facts)}.)" if facts else row.description

    rows: dict[tuple[str, str], list[str]] = {}
    for (row, unit), ids in declared.items():
        rows.setdefault((id_text(ids), obtained(row, unit)), []).append(row.label)
    table = table_or_prose(
        ["Quantity", "Experiments", "How it is obtained"],
        [[_joined_labels(labels), ids, text] for (ids, text), labels in rows.items()],
        col_cap=110,
    )
    return Observations(table, ", ".join(f"{k} = {v}" for k, v in shared.items()))


def _joined_labels(labels):
    """*labels* as one text, those that differ only after their last comma told once: ``Similarity, delta band`` and ``Similarity, theta band`` as ``Similarity: delta band, theta band``."""
    heads: dict[str, list[str]] = {}
    for label in dict.fromkeys(labels):
        head, _, tail = label.rpartition(", ")
        heads.setdefault(head, []).append(tail)
    return "; ".join(
        f"{head}: {', '.join(tails)}"
        if head and len(tails) > 1
        else "; ".join(f"{head}, {tail}" if head else tail for tail in tails)
        for head, tails in heads.items()
    )


def _axis_name(experiment, name, axis) -> str:
    """What the *axis* that an exploration of *experiment* keys *name* is called: the bare name of a parameter of the model, however its path spells it, else its path."""
    from tvbo.run.cells import slots_written

    path = str(slot_of(axis, "parameter", None) or name)
    match slots_written(experiment, path):
        case [("dynamics", "parameters", parameter, "value")]:
            return parameter
        case _:
            return path


def _swept_text(experiment, path):
    """What the axis *path* of *experiment* moves, as a sentence names it: an execution setting by its words, the result a parameter is read from, or the entry of it, by that parameter, a parameter of an external input by its description, which no table of the model holds, or by its name and the input's, any other parameter by its symbol, and another slot of a record with what it belongs to."""
    from tvbo.run.cells import slots_written

    match next(iter(slots_written(experiment, path)), tuple(path.split("."))):
        case ("execution", *_, name) | (*_, "execution", name):
            return f"the {name.replace('_', ' ')}"
        case (*_, "parameters", name, "used", "output"):
            return f"the source of ${symbol_latex(name)}$"
        case (*_, "parameters", name, "used", "sel", axis):
            return f"the {axis.replace('_', ' ')} of ${symbol_latex(name)}$"
        case ("events", event, "parameters", name, "value"):
            events = dict(name_items(slot_of(experiment, "events", None)))
            meant = meaning(dict(name_items(slot_of(events[event], "parameters", None)))[name])
            called = slot_of(events[event], "label", None) or event
            return f"the {clause(meant)}" if meant else f'the {name.replace("_", " ")} of the input "{called}"'
        case ("dynamics", "parameters", name, "value"):
            parameters = dict(name_items(slot_of(slot_of(experiment, "dynamics"), "parameters", None)))
            return f"${display_symbol(parameters.get(name), name)}$"
        case (*_, "state_variables", name, leaf):
            return f"the {leaf.replace('_', ' ')} of ${symbol_latex(name)}$"
        case (*_, "parameters", name, "value") | (*_, "parameters", name):
            return f"${symbol_latex(name)}$"
        case (_, _, *_, owner, leaf):
            return f"the {leaf.replace('_', ' ')} of `{owner}`"
        case (*_, name):
            return f"${symbol_latex(name)}$"


def _sweep_clause(experiment) -> str:
    """What the explorations of *experiment* sweep and over which values; axes that move together (``mode: zip``) are told as one, with their source once where they read the same, and one that several explorations sweep by the ranges they give."""

    def over(names, extent):
        return names + (f" over {extent}" if extent else "")

    told = []
    for exploration in as_list(slot_of(experiment, "explorations", None)):
        axes = [(_axis_name(experiment, name, axis), axis) for name, axis in name_items(slot_of(exploration, "space", None))]
        named = list(dict.fromkeys((_swept_text(experiment, name), _axis_range(axis)) for name, axis in axes))
        if str(slot_of(exploration, "mode", None)) != "zip" or len(named) < 2:
            told += [over(*axis) for axis in named]
            continue
        sources = {source_name(values) if present(values := slot_of(axis, "values", None)) else None for _, axis in axes}
        if len(sources) == 1 and None not in sources:
            told.append(over(f"{listed([name for name, _ in named])} together", f"the values of {sources.pop()}"))
        else:
            told.append(f"{listed([over(*axis) for axis in named])} together")
    ranged = {clause.split(" over ")[0] for clause in told if " over " in clause}
    told = [clause for clause in dict.fromkeys(told) if clause not in ranged]
    return "sweeping " + ", ".join(told) if told else ""


def _noise_clause(experiment, noise) -> str:
    """The noise the models at the nodes of *experiment* are driven by, its own or the integration-level *noise*, empty where none is."""
    nodes = as_list(slot_of(slot_of(experiment, "network"), "nodes", None))
    placed = {node_dynamics_name(node, None) for node in nodes}
    single = slot_of(experiment, "dynamics") is not None
    symbols, amplitudes, kinds = [], [], []
    for model in experiment_models(experiment):
        if not single and str(slot_of(model, "name", "")) not in placed:
            continue
        states = dict(name_items(slot_of(model, "state_variables", None)))
        driving = noise if single else _noise_reaching(noise, states)
        sigmas = {name: sigma for name, sigma in noise_sigmas(model, driving).items() if sigma}
        symbols += [f"${display_symbol(states[name], name)}$" for name in sigmas]
        amplitudes += [format_number(sigma) for sigma in sigmas.values()]
        kinds += [_noise_kind(process) for name, process in noise_processes(model, driving).items() if name in sigmas]
    if not symbols:
        return ""
    kind, amplitude, driven = (" and ".join(dict.fromkeys(entries)) for entries in (kinds, amplitudes, symbols))
    return f"{kind} of amplitude {amplitude} in {driven}"


def _noise_kind(process) -> str:
    """What sets the noise *process* apart: whether its entries are correlated, whether it grows with the state, and the process it runs, left out where it declares one of its own."""
    declared = [slot_of(process, slot) for slot in ("distribution", "function", "pycode")]
    own = any(declared) or slot_of(slot_of(process, "equation"), "rhs")
    time = getattr(process, "correlation_time", None)
    entries = "independent" if slot_of(process, "covariance") is None else "correlated"
    growing = "multiplicative" if slot_of(process, "additive") is False else ""
    kind = "" if own else "Ornstein-Uhlenbeck" if time else "Gaussian"
    lasting = f"(correlation time {format_number(time)})" if time else ""
    return " ".join(filter(None, [entries, growing, kind, "noise", lasting]))


def _noise_reaching(noise, states):
    """The integration-level *noise* as it reaches one model of a network of several, whose state variables are *states*: with those of its ``targets`` the model has, None where it has none of them."""
    targets = list(slot_of(noise, "targets", None) or ())
    reached = [name for name in targets if name in states]
    if not targets:
        return noise
    return noise.model_copy(update={"targets": reached}) if reached else None


def _coupling_clause(experiment, swept) -> str:
    """The parameters of the couplings of *experiment* that no sweep moves, less those that repeat one of the model; one that shares only its name with the model's is told as the coupling's, and one that several couplings give different values with the coupling of each."""
    from tvbo.run.cells import slots_written

    own = dict(name_items(slot_of(slot_of(experiment, "dynamics"), "parameters", None)))
    paths = [path for axis in swept for path in slots_written(experiment, axis) or [tuple(axis.split("."))]]
    moved = {
        path[path.index("parameters") + 1] if "parameters" in path[:-1] else path[-1]
        for path in paths
        if path[0] != "dynamics"
    }
    stated: dict[str, dict[str, str]] = {}
    for coupling in coupling_of([experiment]):
        for name, p in name_items(slot_of(coupling, "parameters", None)):
            if name in moved or (name in own and value_text(own[name]) == value_text(p)):
                continue
            setting = setting_text(p, name)
            told = f"coupling {setting}" if name in own else setting
            stated.setdefault(name, {}).setdefault(told, str(slot_of(coupling, "label") or slot_of(coupling, "name")))
    return ", ".join(
        f"{told} in the coupling `{coupling}`" if len(settings) > 1 else told
        for settings in stated.values()
        for told, coupling in settings.items()
    )


def _delay_clause(network, unit) -> str:
    """The delays of the connections of *network*, or the conduction speed that gives them; empty where its coupling is not delayed or it neither carries any (`Network.delay_source`) nor reads them through a reference (`Network.delays_read_references`)."""
    source = getattr(network, "delay_source", None)
    if not callable(source) or not connections_delayed(network):
        return ""
    if source() is None and not network.delays_read_references():
        return ""
    delays = _delay_text(network, unit)
    if network.delay_declaration() is not None:
        return f"delays from {delays}"
    return f"delays of {delays}" if source() == "edges" else f"conduction speed {delays}" if delays not in ("", "none") else ""


def _setting_clauses(experiment) -> dict[str, str]:
    """The clauses that say how an experiment is run, by what each states."""
    net, integ, unit, nodes = _run_frame(experiment)
    swept = sweep_axes(experiment)
    clauses = {}
    if nodes:
        clauses["nodes"] = plural(int(nodes), "node")
    if nodes != 1:
        connections = {"coupling": _coupling_clause(experiment, swept), "delays": _delay_clause(net, unit)}
        clauses.update({key: clause for key, clause in connections.items() if clause})
    continued = [
        f"${symbol_latex(str(name))}$"
        for continuation in as_list(slot_of(experiment, "continuations", None))
        for name, _ in name_items(slot_of(continuation, "free_parameters", None))
    ]
    if continued:
        program = slot_of(slot_of(experiment, "execution"), "backend", None)
        clauses["solver"] = f"numerical continuation in {', '.join(dict.fromkeys(continued))}" + (
            f" with {program}" if program else ""
        )
        return clauses
    method, step = _stepping(experiment)
    if method:
        at = time_text(step, unit)
        clauses["solver"] = f"{method} at $\\Delta t$ = {at}" if at else str(method)
    if noise := _noise_clause(experiment, slot_of(integ, "noise", None)):
        clauses["noise"] = noise
    if slot_of(integ, "duration", None) is not None:
        clauses["duration"] = f"measured for {time_text(slot_of(integ, 'duration'), unit)}"
    if slot_of(integ, "transient_time", None):
        clauses["transient"] = f"after {time_text(slot_of(integ, 'transient_time'), unit)} that are left out"
    if sweep := _sweep_clause(experiment):
        clauses["sweep"] = sweep
    return clauses


def shared_settings(experiments) -> dict[str, str]:
    """The clause most of *experiments* are run by, for each setting more than half of them state alike: what a report states once, so an experiment names only where it differs (:func:`settings_sentence`)."""
    from collections import Counter

    clauses = [_setting_clauses(exp) for exp in experiments]
    shared = {}
    for key in dict.fromkeys(k for c in clauses for k in c if k != "sweep"):
        clause, count = Counter(c.get(key) for c in clauses).most_common(1)[0]
        if clause is not None and len(clauses) > 1 and 2 * count > len(clauses):
            shared[key] = clause
    return shared


def shared_settings_sentence(shared) -> str:
    """The sentence that states *shared* (:func:`shared_settings`) once for every experiment, empty where nothing is shared."""
    return f"Unless an experiment says otherwise: {', '.join(shared.values())}." if shared else ""
