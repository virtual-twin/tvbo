"""The populations and connections of a network of cells, as a report tells them."""

from __future__ import annotations

from tvbo.report.document.models import model_name
from tvbo.report.document.tables import md_table
from tvbo.report.document.values import format_number, listed, name_items, present, unit_text, value_text
from tvbo.specify.elaboration.connections import edge_param
from tvbo.specify.records import as_list, slot_of


def population_table(network) -> str:
    """The nodes of *network*, a network of populations of cells, with their model and number of cells."""

    def called(node):
        label, ident = slot_of(node, "label", None), slot_of(node, "id")
        return f"{label} ({ident})" if label else str(ident)

    rows = [
        [called(node), record_name(slot_of(node, "dynamics", None)), slot_of(node, "size", None) or 1]
        for node in as_list(slot_of(network, "nodes", None))
    ]
    return md_table(["Population", "Model", "Cells"], rows, aligns=["l", "l", "r"])


def connection_table(network) -> str:
    """The connections between the populations of *network*, those of one synapse and the same settings in one row."""
    rows, columns = {}, {}
    for edge in as_list(slot_of(network, "edges", None)):
        parameters = name_items(slot_of(edge, "parameters", None))
        settings = {name: " ".join(filter(None, [value_text(p), unit_text(slot_of(p, "unit"))])) for name, p in parameters}
        for name in ("weight", "delay", "distance"):
            if name not in settings and (value := edge_param(edge, name)) is not None:
                settings[name] = str(format_number(value))
        columns |= dict.fromkeys(settings)
        synapse = record_name(slot_of(edge, "dynamics", None) or slot_of(edge, "coupling", None))
        rule = str(slot_of(edge, "connectivity", None) or "").replace("_", " ")
        targets = rows.setdefault((synapse, rule, *settings.items()), {})
        targets.setdefault(slot_of(edge, "source"), []).append(slot_of(edge, "target"))
    return md_table(
        ["From and to", "Synapse", "Rule", *(name.replace("_", " ").capitalize() for name in columns)],
        [
            [
                _pairs(targets),
                synapse,
                rule,
                *(dict(settings).get(name, "") for name in columns),
            ]
            for (synapse, rule, *settings), targets in rows.items()
        ],
    )


def _pairs(targets) -> str:
    """Connections, each source with the list of its *targets*, as text; sources with the same targets are told together."""
    sources = {}
    for source, to in targets.items():
        sources.setdefault(tuple(to), []).append(source)
    return "; ".join(f"{listed(of)} to {listed(to)}" for to, of in sources.items())


def record_name(record) -> str:
    """The name of a model a node or an edge names or holds."""
    return record if isinstance(record, str) else model_name(record) if present(record) else ""


def cell_networks(experiments) -> list[tuple[str, str, str]]:
    """The distinct networks of *experiments* whose nodes are populations of cells, each as the ids of its experiments, its :func:`population_table` and its :func:`connection_table`."""
    networks = {}
    for experiment in experiments:
        network = slot_of(experiment, "network")
        if any((slot_of(node, "size", None) or 1) > 1 for node in as_list(slot_of(network, "nodes", None))):
            tables = population_table(network), connection_table(network)
            networks.setdefault(tables, []).append(slot_of(experiment, "id", ""))
    return [(listed(ids), *tables) for tables, ids in networks.items()]
