# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""The map of a ``ScientificArgument`` as a Mermaid flowchart: what backs an entry stands below it, a solid arrow supports and a dashed one challenges, so the thesis is the root at the top."""

from __future__ import annotations

from html import escape

from tvbo.specify.records import as_list, schema_class_of

_ARROWS = {
    "follows_from": '-->|"supports"|',
    "evidence": '-->|"supports"|',
    "despite": '-.-|"granted"|',
    "answers": '-->|"answers"|',
    "attacks": '-.->|"challenges"|',
    "supports": '-->|"supports"|',
    "qualifies": '-.->|"qualifies"|',
    "disputes": '-.->|"challenges"|',
}
"""How each link of an argument, and each bearing of a source on an entry, is drawn."""

_CLASSES = {
    "thesis": "fill:#faf1f1,color:#1a1a1a,stroke:#c0504d,stroke-width:2px",
    "claim": "fill:#e3f0ef,color:#1a1a1a,stroke:#1f7d78",
    "premise": "fill:#f2f2f2,color:#1a1a1a,stroke:#7f7f7f",
    "lemma": "fill:#ffffff,color:#1a1a1a,stroke:#333333",
    "definition": "fill:#ffffff,color:#1a1a1a,stroke:#7f7f7f",
    "evidence": "fill:#e8eef7,color:#1a1a1a,stroke:#3b6ea5",
    "source": "fill:#ffffff,color:#1a1a1a,stroke:#b0b0b0",
    "objection": "fill:#fff7e6,color:#1a1a1a,stroke:#c77f0a",
    "pending": "stroke-dasharray:4 3",
}
"""The look of each kind of entry; a piece of evidence that does not exist yet has a dashed frame."""


def _text(*parts) -> str:
    """The *parts* that are given, one per line, as the text of a node, with the two signs Mermaid reads itself, ``#`` and the quotation mark, as its own codes."""
    written = (escape(str(part), quote=False).replace("#", "#35;").replace('"', "#quot;") for part in parts if part)
    return "<br/>".join(written)


def _kind(entry) -> str:
    """The class of the map *entry* is drawn in: the role of a proposition, a lemma's where it states none."""
    kinds = {"TermDefinition": "definition", "EvidenceItem": "evidence", "Objection": "objection"}
    return kinds.get(schema_class_of(type(entry))) or str(entry.role or "lemma")


def mermaid(argument) -> str:
    """The map of *argument*, as the source of a Mermaid flowchart. Replies stand in the text of the argument and are not drawn; the outcome of an objection is part of its node."""
    entries = argument.entries()
    nodes = {entry.id: f"n{n}" for n, entry in enumerate(entries)}
    lines = ["flowchart BT"]
    for entry in entries:
        title = getattr(entry, "label", None) or getattr(entry, "term", None) or getattr(entry, "statement", None)
        ending = getattr(entry, "outcome", None)
        lines.append(f'  {nodes[entry.id]}["{_text(entry.id, title, ending and f"ends as {ending}")}"]:::{_kind(entry)}')
        if str(getattr(entry, "status", "")) == "pending":
            lines.append(f"  class {nodes[entry.id]} pending")
    lines += [
        f"  {nodes[source]} {_ARROWS[relation]} {nodes[target]}"
        for source, relation, target in argument.links()
        if source in nodes and target in nodes
    ]
    sources: dict = {}
    for entry in entries:
        for cited in as_list(getattr(entry, "cites", None)):
            if cited.citekey not in sources:
                sources[cited.citekey] = f"s{len(sources)}"
                lines.append(f'  {sources[cited.citekey]}(["{_text(cited.citekey)}"]):::source')
            lines.append(f"  {sources[cited.citekey]} {_ARROWS[str(cited.bearing)]} {nodes[entry.id]}")
    return "\n".join([*lines, *(f"  classDef {name} {look}" for name, look in _CLASSES.items())]) + "\n"
