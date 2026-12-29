# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""A ``ScientificArgument`` in the two vocabularies in which others exchange arguments, as RDF in Turtle.

Micropublications (http://purl.org/mp/) hold statements with the data, references and other statements that support or challenge them. The Argument Interchange Format (http://www.arg.dundee.ac.uk/aif) never joins two statements directly: between them stands a node for the step, an inference (``RA-node``) or a conflict (``CA-node``), so it alone can say that an objection attacks a step and not its conclusion.

Both leave out what neither has a term for: what is granted (``despite``), which premise a claim answers (``answers``), and the formulas. A source that qualifies an entry is left out of the Argument Interchange Format, which knows support and conflict only. The role of a proposition, its kind of inference and the outcome of an objection are written as terms of the TVB-O ontology beside those of the vocabulary.
"""

from __future__ import annotations

from collections import defaultdict
from urllib.parse import quote

from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef

from tvbo.explore.database import NAMESPACE
from tvbo.specify.records import as_list

MP = Namespace("http://purl.org/mp/")
AIF = Namespace("http://www.arg.dundee.ac.uk/aif#")
TVBO = Namespace(NAMESPACE)
DOI = "https://doi.org/"

SCHEMES = {
    "deduction": AIF.Deductive_Inference,
    "best_explanation": AIF.EvidenceToHypothesis_Inference,
    "conditional": AIF.ModusPonens_Inference,
    "generalisation": AIF.Inductive_Inference,
    "existence": AIF.Example_Inference,
    "conjunction": AIF.Deductive_Inference,
}
"""The scheme of the Argument Interchange Format each kind of inference fulfils, as the schema maps it."""

_OWN_TERMS = {
    "role": "PropositionRole",
    "inference": "InferenceKind",
    "outcome": "ObjectionOutcome",
    "status": "EvidenceStatus",
}
"""The slots written as terms of the TVB-O ontology, each with the enumeration its values belong to."""


def _doi(doi: str) -> str:
    """The address of *doi*, which may be given as one, with the signs an IRI cannot hold encoded."""
    return DOI + quote(doi.strip().removeprefix(DOI), safe="/")


class _Entries(Namespace):
    """The namespace of the entries of an argument, which encodes what an IRI cannot hold of their identifiers."""

    def __getitem__(self, ident: str) -> URIRef:
        return URIRef(self + quote(ident, safe=""))


def _names(argument) -> _Entries:
    """The namespace the entries of *argument* are named in: its publication's DOI, else a name of its own from its citekey, which resolves nowhere.

    Raises:
        ValueError: The argument states neither.
    """
    if argument.doi:
        return _Entries(f"{_doi(argument.doi)}#")
    if argument.citekey:
        return _Entries(f"urn:tvbo:argument:{quote(argument.citekey, safe='')}:")
    raise ValueError("the argument states neither `doi` nor `citekey`, so its entries have no name outside its file")


def _graph(argument, **prefixes) -> tuple[Graph, _Entries]:
    """An empty graph with its *prefixes*, and the namespace of the entries of *argument*."""
    graph, names = Graph(), _names(argument)
    for prefix, namespace in {**prefixes, "tvbo": TVBO, "arg": names}.items():
        graph.bind(prefix, namespace)
    return graph, names


def _texts(argument):
    """The name, the record and the text of every entry of *argument* and of every reply."""
    for name, entry in argument.named_entries():
        stated = getattr(entry, "statement", None) or entry.description or entry.label
        yield name, entry, f"{entry.term}: {stated}" if getattr(entry, "term", None) else stated


def _write_entry(graph: Graph, node: URIRef, entry, kind: URIRef, text_property: URIRef, text: str | None) -> None:
    """State *entry* as *node*: its class in the vocabulary, its text, its short form and what TVB-O says of it."""
    graph.add((node, RDF.type, kind))
    if text:
        graph.add((node, text_property, Literal(text)))
    if getattr(entry, "label", None):
        graph.add((node, RDFS.label, Literal(entry.label)))
    for slot, enumeration in _OWN_TERMS.items():
        if value := getattr(entry, slot, None):
            graph.add((node, TVBO[slot], TVBO[f"{enumeration}#{value}"]))


def _citations(argument):
    """Every place in another publication an entry cites, as ``(name, entry, source, text)``; an entry's places are numbered in the order it cites them."""
    for entry in argument.entries():
        for n, source in enumerate(as_list(getattr(entry, "cites", None)), start=1):
            place = ", ".join(filter(None, (source.citekey, source.locus)))
            yield f"{entry.id}-source{n}", entry, source, f"{place}: {source.taken}" if source.taken else place


def _answered(argument) -> set:
    """The objections that end as answered, whose replies refute them; the replies to any other say what stands."""
    return {o.id for o in as_list(argument.objections) if str(o.outcome) == "answered"}


def _conclusions(argument) -> list:
    """What *argument* argues as a whole: the parts of the thesis no other part follows from, or without a thesis its claims."""
    propositions = as_list(argument.propositions)
    theses = [p for p in propositions if str(p.role) == "thesis"]
    used = {source for p in theses for source in as_list(p.follows_from)}
    return [p for p in theses if p.id not in used] or [p for p in propositions if str(p.role) == "claim"]


def to_micropublication(argument) -> str:
    """*argument* as a micropublication, in Turtle: it ``argues`` the thesis, or its claims where it states none, and holds every entry with what supports and what challenges it.

    Raises:
        ValueError: The argument states neither a `doi` nor a `citekey` to name its entries by.
    """
    graph, names = _graph(argument, mp=MP)
    whole = names["argument"]
    graph.add((whole, RDF.type, MP.Micropublication))
    evidence = {e.id for e in as_list(argument.evidence_items)}
    argued = {p.id for p in _conclusions(argument)}
    for name, entry, text in _texts(argument):
        kind = MP.Claim if name in argued else MP.Data if name in evidence else MP.Statement
        _write_entry(graph, names[name], entry, kind, MP.value if name in evidence else MP.statement, text)
        graph.add((whole, MP.argues if name in argued else MP.hasElement, names[name]))
    answered = _answered(argument)
    for source, relation, target in argument.links():
        if relation in ("follows_from", "evidence"):
            graph.add((names[source], MP.dataSupports if source in evidence else MP.supports, names[target]))
        elif relation == "attacks" or (relation == "replies" and target in answered):
            graph.add((names[source], MP.directlyChallenges, names[target]))
    bearings = {"supports": MP.supports, "qualifies": MP.qualifies, "disputes": MP.challenges}
    for name, entry, source, text in _citations(argument):
        node = names[name]
        graph.add((node, RDF.type, MP.Reference))
        graph.add((node, MP.citation, Literal(text)))
        graph.add((node, bearings[str(source.bearing)], names[entry.id]))
        graph.add((whole, MP.hasElement, node))
        if source.doi:
            graph.add((node, MP.represents, URIRef(_doi(source.doi))))
    return graph.serialize(format="turtle")


def to_aif(argument) -> str:
    """*argument* in the Argument Interchange Format, in Turtle.

    An entry, a source or a reply is an ``I-node``. What an entry follows from is taken together in one inference; its evidence is a second and each source a further one, since each backs it on its own. An objection to an inference conflicts with the steps to the entry it attacks, from what it follows from and from its evidence, where it has any, and any other with the entry itself.

    Raises:
        ValueError: The argument states neither a `doi` nor a `citekey` to name its entries by.
    """
    graph, names = _graph(argument, aif=AIF)

    steps = defaultdict(list)

    def infer(name: str, premises, conclusion, scheme: URIRef | None = None) -> None:
        graph.add((names[name], RDF.type, AIF["RA-node"]))
        graph.add((names[name], AIF.hasConclusion, conclusion))
        for premise in premises:
            graph.add((names[name], AIF.hasPremise, premise))
        if scheme is not None:
            graph.add((names[name], AIF.fulfils, scheme))

    def conflict(name: str, attacker: URIRef, attacked: URIRef) -> None:
        graph.add((names[name], RDF.type, AIF["CA-node"]))
        graph.add((names[name], AIF.hasConflictingElement, attacker))
        graph.add((names[name], AIF.hasConflictedElement, attacked))

    for name, entry, text in _texts(argument):
        _write_entry(graph, names[name], entry, AIF["I-node"], AIF.claimText, text)
        if premises := as_list(getattr(entry, "follows_from", None)):
            kind = str(getattr(entry, "inference", None))
            infer(f"{name}-step", [names[p] for p in premises], names[name], SCHEMES.get(kind))
            steps[name].append(f"{name}-step")
        if evidence := as_list(getattr(entry, "evidence", None)):
            infer(f"{name}-evidence", [names[e] for e in evidence], names[name], AIF.EvidenceToHypothesis_Inference)
            steps[name].append(f"{name}-evidence")
    answered = _answered(argument)
    for o in as_list(argument.objections):
        aims = {str(aim) for aim in as_list(o.aim)}
        for entry in as_list(o.attacks):
            attacked = steps[entry] if "inference" in aims else []
            for step in attacked:
                conflict(f"{o.id}-against-{step}", names[o.id], names[step])
            if not attacked or aims - {"inference"}:
                conflict(f"{o.id}-against-{entry}", names[o.id], names[entry])
        for reply in as_list(o.replies) if o.id in answered else ():
            name = argument.reply_name(o, reply)
            conflict(f"{name}-against-{o.id}", names[name], names[o.id])
    for name, entry, source, text in _citations(argument):
        node = names[name]
        bearing = str(source.bearing)
        if bearing == "qualifies":
            continue
        graph.add((node, RDF.type, AIF["I-node"]))
        graph.add((node, AIF.claimText, Literal(text)))
        if bearing == "supports":
            infer(f"{name}-step", [node], names[entry.id])
        else:
            conflict(f"{name}-against-{entry.id}", node, names[entry.id])
    return graph.serialize(format="turtle")
