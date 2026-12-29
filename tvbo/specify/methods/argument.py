# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""What a ``ScientificArgument`` record does: load itself, answer for its entries by identifier, give the links between them and state its formulas."""

from __future__ import annotations

from typing import NamedTuple

from tvbo.specify.methods._runtime import YamlDocument
from tvbo.specify.records import as_list


class Link(NamedTuple):
    """One link of an argument, between the names of two entries (:meth:`ScientificArgumentMethods.named_entries`)."""

    source: str
    relation: str
    target: str


class ScientificArgumentMethods(YamlDocument):
    """The argument of a publication as entries that name each other.

    Example:
        >>> from tvbo import ScientificArgument
        >>> argument = ScientificArgument.from_string('''
        ... propositions:
        ...   - {id: P1, role: premise, statement: Code can differ from its paper.}
        ...   - {id: L1, role: lemma, statement: A paper does not settle a study., follows_from: [P1], inference: deduction}
        ... ''')
        >>> argument.links()
        [Link(source='P1', relation='follows_from', target='L1')]
    """

    def entries(self) -> list:
        """Every entry in the order of the document: the definitions, the propositions, the evidence and the objections."""
        return [
            entry
            for slot in (self.definitions, self.propositions, self.evidence_items, self.objections)
            for entry in as_list(slot)
        ]

    @staticmethod
    def reply_name(objection, reply) -> str:
        """The name of *reply* among the entries of an argument, as its identifier is its objection's own (``O1-A2``)."""
        return f"{objection.id}-{reply.id}"

    def named_entries(self) -> list[tuple[str, object]]:
        """Every entry with its identifier, each objection followed by its replies (:meth:`reply_name`)."""
        named = []
        for entry in self.entries():
            named.append((entry.id, entry))
            named += [(self.reply_name(entry, reply), reply) for reply in as_list(getattr(entry, "replies", None))]
        return named

    def links(self) -> list[Link]:
        """Every link between two entries, each named by the slot that states it and read from the entry it starts at.

        ``follows_from``, ``evidence`` and ``despite`` run from what backs or is granted to the proposition that names it, ``answers`` and ``attacks`` from the entry that names the other, and ``replies`` from a reply to its objection. The sources of an entry are no entries and stay with it (``cites``).
        """
        links = []
        for p in as_list(self.propositions):
            backed = (
                (source, slot) for slot in ("follows_from", "evidence", "despite") for source in as_list(getattr(p, slot))
            )
            links += [Link(source, slot, p.id) for source, slot in backed]
            links += [Link(p.id, "answers", premise) for premise in as_list(p.answers)]
        for o in as_list(self.objections):
            links += [Link(o.id, "attacks", entry) for entry in as_list(o.attacks)]
            for reply in as_list(o.replies):
                name = self.reply_name(o, reply)
                links += [Link(source, "follows_from", name) for source in as_list(reply.follows_from)]
                links.append(Link(name, "replies", o.id))
        return links

    def formula_latex(self, entry) -> str | None:
        """The ``formula`` of *entry*, one of this argument's propositions or definitions, as LaTeX in the declared symbols, None where it states none.

        Raises:
            ValueError: The formula cannot be read (:func:`tvbo.specify.equations.logic.parse_formula`).
        """
        from tvbo.specify.equations.logic import formula_latex

        return formula_latex(entry.formula, self.symbols) if entry.formula else None
