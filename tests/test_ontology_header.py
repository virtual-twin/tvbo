"""The header `make gen-merged` stamps on `tvbo.owl` names the people behind the ontology by ORCID iD, and one of them as the person to contact."""

from __future__ import annotations

from pathlib import Path

from rdflib import DCTERMS, Graph, Namespace, URIRef

HEADER = Path(__file__).parents[1] / "ontology" / "tvbo-header.ttl"
ONTOLOGY = URIRef("https://w3id.org/tvbo/tvbo.owl")
SCHEMA = Namespace("http://schema.org/")


def test_the_maintainer_is_one_named_creator_and_every_creator_has_a_name():
    header = Graph().parse(HEADER)
    creators = set(header.objects(ONTOLOGY, DCTERMS.creator))
    maintainers = set(header.objects(ONTOLOGY, SCHEMA.maintainer))

    assert len(maintainers) == 1 and maintainers <= creators
    assert all(str(creator).startswith("https://orcid.org/") for creator in creators)
    assert all(header.value(creator, SCHEMA.name) for creator in creators)
