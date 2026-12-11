#!/usr/bin/env python3
"""Describe the modules of the merged ontology, so that what each module's header says outlives the merge.

`make gen-merged` unions the modules' axioms under the one header of `tvbo-header.ttl`, which drops every module's own header: its IRI, title, description, licence and, for a module derived from third-party material, its source and rights. This writes each header as the description of a `void:Dataset` that is `dcterms:isPartOf` the merged ontology, into a module that `make gen-merged` merges like the others.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from canonical_ttl import write_canonical
from rdflib import Graph, URIRef
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, VOID
from rdflib.util import guess_format

MERGED = URIRef("https://w3id.org/tvbo/tvbo.owl")


def describe(paths: list[pathlib.Path]) -> Graph:
    """The description of every ontology header found in *paths*: its annotations, without the OWL statements that make it a header."""
    out = Graph()
    out.bind("void", VOID)
    for path in paths:
        module = Graph().parse(path, format=guess_format(str(path)))
        for prefix, namespace in module.namespaces():
            out.bind(prefix, namespace, override=False)
        for header in module.subjects(RDF.type, OWL.Ontology):
            out.add((header, RDF.type, VOID.Dataset))
            out.add((header, DCTERMS.isPartOf, MERGED))
            for predicate, value in module.predicate_objects(header):
                if predicate != RDF.type and not predicate.startswith(str(OWL)):
                    out.add((header, predicate, value))
            title = min(module.objects(header, DCTERMS.title), key=lambda literal: literal.n3(), default=None)
            if (header, RDFS.label, None) not in out and title is not None:
                out.add((header, RDFS.label, title))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("modules", nargs="+", type=pathlib.Path, help="The ontology files `make gen-merged` merges")
    ap.add_argument("-o", "--output", type=pathlib.Path, required=True)
    args = ap.parse_args()
    write_canonical(describe(args.modules), args.output)
    print(f"✓ {args.output}: the modules of the merged ontology")
    return 0


if __name__ == "__main__":
    sys.exit(main())
