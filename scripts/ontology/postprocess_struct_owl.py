#!/usr/bin/env python3
"""Post-process the Turtle `gen-owl` writes for the LinkML schema into `tvb-o-struct.owl` (T-box).

LinkML's `gen-owl` emits a usable OWL file but stops short of the publication-readiness items in §2.3 of the ontology restructuring plan:

* canonical ontology IRI (`https://w3id.org/tvbo/struct`) instead of the synthetic `https://w3id.org/tvbo.owl.ttl`;
* `owl:versionIRI` pinned to the schema `version`;
* `owl:versionInfo` mirroring `pav:version`;
* `dcterms:created` / `dcterms:modified` / `dcterms:creator` / `dcterms:contributor` / `dcterms:description`;
* an `rdfs:label` in words on every TVB-O class, property and enum value, unique among the terms of the T-box, with the name the schema gives it as its `skos:notation`;
* no triple for a LinkML annotation tag;
* a slot's `equals_string` as the one-value data range it means;
* a slot's `pattern` without the anchors XML Schema reads as characters;
* a range that mixes data ranges with classes as the members its property's kind can take;
* a union or intersection of one distinct member as that member;
* one kind for every property, and fillers of that kind only;
* a property's range only where every class that restricts the property stays within it;
* a description of every schema module that terms are `skos:inScheme` of;
* the definition of a class on the TVB-O class it names as its `class_uri` from another module.

We do this as a post-process rather than fighting LinkML's emitter so that future LinkML upgrades remain drop-in.

The result is a pure function of the schema: every header date comes from the schema rather than the clock, and the graph is written through `canonical_ttl.write_canonical` as RDF/XML, the syntax the file's `.owl` name promises, so regenerating from an unchanged schema reproduces the file byte for byte.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from collections import Counter
from urllib.parse import unquote

import yaml
from _schema import SCHEMA, phrase, term_label
from canonical_ttl import write_canonical
from linkml.generators.owlgen import OwlSchemaGenerator
from linkml_runtime.utils.schemaview import SchemaView
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, SKOS, XSD

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_OWL = REPO / "ontology" / "tvb-o-struct.owl"

CANONICAL_IRI = URIRef("https://w3id.org/tvbo/struct")
TVBO = Namespace("https://w3id.org/tvbo/")
PAV = Namespace("http://purl.org/pav/")
SLOT_TYPES = (OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty)


def _retype_float_facets(g: Graph) -> None:
    """Retype numeric facet literals on ``xsd:float`` datatype restrictions.

    LinkML's ``gen-owl`` emits a float slot's ``minimum_value`` / ``maximum_value`` bounds as bare ``0e+00`` / ``1e+00`` literals, which Turtle types as ``xsd:double``. HermiT rejects an ``xsd:double`` facet value on an ``owl:onDatatype xsd:float`` restriction (``the maxInclusive facet takes only floats as values when used on an xsd:float datatype``); ELK does not check facets, so only HermiT surfaces it. Re-typing each facet literal to ``xsd:float`` makes the restriction internally consistent for both reasoners.
    """
    facet_predicates = (XSD.minInclusive, XSD.maxInclusive, XSD.minExclusive, XSD.maxExclusive)
    for datatype_node in set(g.subjects(OWL.onDatatype, XSD.float)):
        for restriction_list in g.objects(datatype_node, OWL.withRestrictions):
            for facet_node in g.items(restriction_list):
                for facet in facet_predicates:
                    for value in list(g.objects(facet_node, facet)):
                        retyped = Literal(value.toPython(), datatype=XSD.float)
                        if retyped != value:
                            g.remove((facet_node, facet, value))
                            g.add((facet_node, facet, retyped))


def _equals_string_as_one_of(g: Graph, view: SchemaView) -> None:
    """Write each slot's `equals_string` as the one-value data range it means.

    `gen-owl` writes `equals_string: "tvbo:Network"` as an `xsd:pattern` facet, which reads the value as a regular expression, not as the literal string. ROBOT's `query` round trip drops that anonymous restriction's `rdfs:Datatype` type, so OWLAPI reads the filler as a class it cannot parse and mints `owlapi/error#ErrorN` for it. `owl:oneOf ("tvbo:Network")` states the value exactly and survives the round trip.

    Args:
        g: The parsed T-box, mutated in place.
        view: The LinkML schema with its imports, read for every class's `slot_usage`.
    """
    values = {
        (URIRef(view.get_uri(slot, expand=True)), usage.equals_string)
        for cls in view.all_classes().values()
        for slot, usage in (cls.slot_usage or {}).items()
        if usage.equals_string
    }
    for restriction, prop in list(g.subject_objects(OWL.onProperty)):
        filler = g.value(restriction, OWL.allValuesFrom)
        facets = g.value(filler, OWL.withRestrictions) if filler is not None else None
        patterns = [str(o) for item in g.items(facets) for o in g.objects(item, XSD.pattern)] if facets is not None else []
        if len(patterns) != 1 or (prop, patterns[0]) not in values:
            continue
        for item in list(g.items(facets)):
            g.remove((item, None, None))
        Collection(g, facets).clear()
        g.remove((filler, OWL.withRestrictions, None))
        g.remove((filler, OWL.onDatatype, None))
        _one_of(g, filler, patterns)


def _patterns_without_anchors(g: Graph) -> None:
    """Write every `xsd:pattern` facet without the `^` it starts with and the `$` it ends with.

    An XML Schema pattern always matches the whole value and reads `^` and `$` as the characters themselves, so the schema's `^tvbo:[A-Z][A-Za-z0-9]*$`, which `gen-owl` copies as it stands, holds no `tvbo:Network`.

    Args:
        g: The parsed T-box, mutated in place.
    """
    for facet, pattern in list(g.subject_objects(XSD.pattern)):
        g.set((facet, XSD.pattern, Literal(pattern.removeprefix("^").removesuffix("$"), datatype=pattern.datatype)))


def _one_of(g: Graph, data_range, values: list[str]) -> None:
    """State that *data_range* holds exactly the strings *values*."""
    members = BNode()
    Collection(g, members, [Literal(value) for value in values])
    g.add((data_range, OWL.oneOf, members))


def _operands(g: Graph, node):
    """The list node of the operands of *node* when it is a union or an intersection, else None."""
    return g.value(node, OWL.unionOf) or g.value(node, OWL.intersectionOf)


def _combinations(g: Graph) -> list:
    """Every union and intersection in *g*, with the list node of its operands."""
    return [(s, o) for p in (OWL.unionOf, OWL.intersectionOf) for s, o in g.subject_objects(p)]


def _see_also_classes(g: Graph, prop: URIRef, node) -> None:
    """Point the datatype property *prop* with `rdfs:seeAlso` at every named class *node* is or combines, which a data range cannot hold."""
    for cls in _named_members(g, node):
        if not _is_data_range(g, cls):
            g.add((prop, RDFS.seeAlso, cls))


def _is_data_range(g: Graph, node) -> bool:
    """Whether the class expression or data range *node* is a data range: a datatype, a datatype restriction, a set of literals, or a union or intersection of data ranges."""
    if isinstance(node, URIRef):
        return node in XSD or node == RDFS.Literal or (node, RDF.type, RDFS.Datatype) in g
    if (node, OWL.onDatatype, None) in g or (node, RDF.type, RDFS.Datatype) in g:
        return True
    one_of = g.value(node, OWL.oneOf)
    if one_of is not None:
        return all(isinstance(member, Literal) for member in g.items(one_of))
    combined = _operands(g, node)
    return combined is not None and all(_is_data_range(g, member) for member in g.items(combined))


def _named_members(g: Graph, node) -> list:
    """The named classes and datatypes *node* is, restricts or combines, through nested unions and intersections, a set of literals by their datatypes."""
    if isinstance(node, URIRef):
        return [node]
    if (base := g.value(node, OWL.onDatatype)) is not None:
        return [base]
    if (one_of := g.value(node, OWL.oneOf)) is not None:
        return [member.datatype or XSD.string for member in g.items(one_of) if isinstance(member, Literal)]
    combined = _operands(g, node)
    return [leaf for member in g.items(combined) for leaf in _named_members(g, member)] if combined is not None else []


def _properties_holding(g: Graph, node) -> set:
    """The properties whose `rdfs:range` or whose `owl:allValuesFrom` restriction holds the class expression *node*, directly or as a member of an enclosing union or intersection."""
    found = set()
    for holder, predicate in g.subject_predicates(node):
        if predicate == RDFS.range:
            found.add(holder)
        elif predicate == OWL.allValuesFrom:
            found.add(g.value(holder, OWL.onProperty))
        elif predicate in (RDF.first, RDF.rest, OWL.unionOf, OWL.intersectionOf):
            found |= _properties_holding(g, holder)
    return found


def _fillers(g: Graph, prop: URIRef) -> list:
    """The ranges of *prop*: its `rdfs:range` and the filler of every `owl:allValuesFrom` restriction on it, with the holder and predicate that state each."""
    found = [(prop, RDFS.range, rng) for rng in g.objects(prop, RDFS.range)]
    for restriction in g.subjects(OWL.onProperty, prop):
        found += [(restriction, OWL.allValuesFrom, filler) for filler in g.objects(restriction, OWL.allValuesFrom)]
    return found


def _drop_expression(g: Graph, node) -> None:
    """Remove the anonymous class expression or data range *node* and every anonymous node it holds."""
    if isinstance(node, URIRef):
        return
    for _, _, held in list(g.triples((node, None, None))):
        _drop_expression(g, held)
    g.remove((node, None, None))


def _one_kind_per_property(g: Graph, enums: set[URIRef]) -> None:
    """Declare every property `gen-owl` declares both an object and a datatype property as one of them: an object property where any class but an enum ranges it, a datatype property otherwise.

    `gen-owl` mints one property per slot name, and the classes that declare an attribute of that name give it different ranges: `atlas` is a BrainAtlas in one and a string in another, `format` a `SparseFormat` in one and a string in another. OWL 2 DL holds a property to one kind. Where an object can be written, the literal beside it is the YAML dialect's way to name or abbreviate one (an atlas by name, a coupling by its key, a node by index), so the property is an object property; where none can, the values are literals and an enum lists the spellings they may take.

    Args:
        g: The parsed T-box, mutated in place.
        enums: The IRIs `gen-owl` gives the schema's enums.
    """
    for prop in set(g.subjects(RDF.type, OWL.ObjectProperty)) & set(g.subjects(RDF.type, OWL.DatatypeProperty)):
        leaves = [leaf for _, _, filler in _fillers(g, prop) for leaf in _named_members(g, filler)]
        object_form = any(leaf not in enums and not _is_data_range(g, leaf) for leaf in leaves)
        g.remove((prop, RDF.type, OWL.DatatypeProperty if object_form else OWL.ObjectProperty))


def _expressions_match_property_kind(g: Graph) -> None:
    """Reduce every union or intersection that mixes data ranges with classes to the members its property can take: the data ranges for a datatype property, which points at the classes with `rdfs:seeAlso`, the classes for an object property.

    `any_of` lets a slot take a literal or an object: `unit` a `UnitEnum` value or any string, `Edge.coupling` an inline Coupling or the key of a declared one, `n_parallel` a `ScalarValue`, an integer or `auto`. `gen-owl` writes such a slot's range and every `owl:allValuesFrom` on it as a union of its `any_of` ranges, intersected with its `range` where it has one, so classes and data ranges meet in one expression. OWL 2 DL forbids that: OWLAPI reads a datatype in a class expression as a class, and from then on parses every `owl:allValuesFrom` on that datatype in the ontology as an object restriction, punning each datatype property it restricts. The property's kind says what its values are, an enum value or the individual a shorthand names, so the members of the other kind go and the expression is typed as what remains.

    Args:
        g: The parsed T-box, mutated in place.

    Raises:
        SystemExit: A mixed expression held by no property, or by properties of more than one kind.
    """
    for node, members in _combinations(g):
        items = list(g.items(members))
        data = [member for member in items if _is_data_range(g, member)]
        classes = [member for member in items if member not in data]
        if not data or not classes:
            continue
        props = _properties_holding(g, node)
        kinds = {kind for prop in props for kind in (OWL.DatatypeProperty, OWL.ObjectProperty) if (prop, RDF.type, kind) in g}
        if len(kinds) != 1:
            raise SystemExit(
                f"An expression of {[str(m) for m in items]} holds values of {sorted(map(str, props))}, which are not properties of one kind."
            )
        data_property = kinds == {OWL.DatatypeProperty}
        keep, drop = (data, classes) if data_property else (classes, data)
        if data_property:
            for prop in props:
                for member in classes:
                    _see_also_classes(g, prop, member)
        Collection(g, members).clear()
        for member in drop:
            _drop_expression(g, member)
        Collection(g, members, keep)
        g.remove((node, RDF.type, None))
        g.add((node, RDF.type, RDFS.Datatype if data_property else OWL.Class))


def _collapse_one_member_expressions(g: Graph) -> None:
    """Replace every union or intersection with one distinct member by that member.

    OWL 2 needs two operands in either, and `gen-owl` writes a slot's `range` beside its `any_of` as their intersection, so a slot whose `any_of` repeats its range, or narrows to it, yields `intersectionOf(X, X)`, which OWLAPI reads as a one-operand intersection.

    Args:
        g: The parsed T-box, mutated in place.
    """
    collapsed = True
    while collapsed:
        collapsed = False
        for node, members in _combinations(g):
            distinct = list(dict.fromkeys(g.items(members)))
            if len(distinct) != 1 or (node, None, members) not in g:
                continue
            for holder, held_by in list(g.subject_predicates(node)):
                g.remove((holder, held_by, node))
                g.add((holder, held_by, distinct[0]))
            Collection(g, members).clear()
            g.remove((node, None, None))
            collapsed = True


def _fillers_match_property_kind(g: Graph, spellings: dict[URIRef, list[str]]) -> None:
    """Give every range and `owl:allValuesFrom` restriction a filler of its property's kind: an enum on a datatype property becomes the set of its permissible values' spellings, any other filler of the other kind goes, and a datatype property points with `rdfs:seeAlso` at each class it loses.

    `gen-owl` writes a slot's range as its filler whatever kind the property takes: `xsd:anyURI` for a slot that `implements: owl:ObjectProperty` over `uriorcurie`, an enum for a datatype property whose other classes take a string. Either is outside OWL 2 DL, and OWLAPI repairs it by declaring the property of the other kind as well, punning it.

    Args:
        g: The parsed T-box, mutated in place.
        spellings: The permissible values of every enum, by the IRI `gen-owl` gives it.
    """
    for prop in {s for t in (OWL.ObjectProperty, OWL.DatatypeProperty) for s in g.subjects(RDF.type, t)}:
        data_property = (prop, RDF.type, OWL.DatatypeProperty) in g
        for holder, predicate, filler in _fillers(g, prop):
            if _is_data_range(g, filler) == data_property:
                continue
            if data_property:
                _see_also_classes(g, prop, filler)
            g.remove((holder, predicate, filler))
            if data_property and filler in spellings:
                one_of = BNode()
                g.add((one_of, RDF.type, RDFS.Datatype))
                _one_of(g, one_of, spellings[filler])
                g.add((holder, predicate, one_of))
                continue
            if predicate == OWL.allValuesFrom:
                g.remove((None, None, holder))
                g.remove((holder, None, None))
            _drop_expression(g, filler)


def _range_holds_in_every_class(g: Graph) -> None:
    """Drop the `rdfs:range` of every property that some class restricts to a class or datatype outside it, and leave the restriction each class states for itself.

    `gen-owl` mints one property per slot name and ranges it by the slot of that name, while a class that declares its own attribute of the name restricts it to another range: `id` is an integer slot, and a string in `ReplicationTarget`. A range holds of every use of the property, so a class that requires such a value could have no instance.

    Args:
        g: The parsed T-box, mutated in place.
    """
    for prop, rng in list(g.subject_objects(RDFS.range)):
        within = set(_named_members(g, rng))
        members = [member for _, _, filler in _fillers(g, prop) for member in _named_members(g, filler)]
        if all(within & set(g.transitive_objects(member, RDFS.subClassOf)) for member in members):
            continue
        g.remove((prop, RDFS.range, rng))
        _drop_expression(g, rng)


def _describe_schemes(g: Graph, view: SchemaView) -> None:
    """Describe every TVB-O schema module that terms are `skos:inScheme` of as the `skos:ConceptScheme` it is, labelled with the module's title and defined by its description.

    `gen-owl` files each term under the `id` of the schema module that declares it and says nothing about that IRI, so a reader who follows `skos:inScheme` finds no statement about it.

    Args:
        g: The parsed T-box, mutated in place.
        view: The LinkML schema with its imports, read for every module's `id`, `title` and `description`.
    """
    for module in view.all_schema():
        scheme = URIRef(module.id)
        in_namespace = str(scheme) == str(TVBO).rstrip("/") or scheme.startswith(str(TVBO))
        if (None, SKOS.inScheme, scheme) not in g or not in_namespace:
            continue
        g.add((scheme, RDF.type, SKOS.ConceptScheme))
        g.add((scheme, RDFS.label, Literal(module.title or module.name)))
        if module.description:
            g.add((scheme, SKOS.definition, Literal(module.description.strip())))


def _split_scope(local: str) -> tuple[str | None, str]:
    """Split the local name of a TVB-O class or property into the module path it is nested in, its own `/` written as `.` (`study/role`: `study`, `role`), and its bare name; a top-level term (`license`) has no module.

    Args:
        local: The IRI after `https://w3id.org/tvbo/`, without a `#` fragment.

    Returns:
        The module, or `None` for a top-level term, and the bare name.
    """
    head, _, tail = local.rpartition("/")
    return (head.replace("/", "."), tail) if head and tail else (None, local)


def _drop_annotation_tags(g: Graph) -> None:
    """Remove the triples `gen-owl` writes for a LinkML annotation tag such as `collection_key` or `simple_dict_value`.

    Their predicate is a TVB-O IRI that no property declares, and they direct the YAML dialect, which `hatch_build.py` reads from the schema, not the ontology.

    Args:
        g: The parsed T-box, mutated in place.
    """
    declared = {s for t in SLOT_TYPES for s in g.subjects(RDF.type, t)}
    for predicate in {p for p in g.predicates() if p.startswith(TVBO) and p not in declared}:
        g.remove((None, predicate, None))


def _label_terms(g: Graph, view: SchemaView) -> None:
    """Label every TVB-O class, property and enum value in words, and keep the name the schema gives it as its `skos:notation`.

    A property is labelled in lower case (`model type`), a class in sentence case (`Simulation experiment`, or its `title`: `Dynamical system` for `Dynamics`), and an enum value as written, a `_` as a space, followed by its enum (`neural mass (model type)`), since one value recurs across enums (`time` in `DimensionType`, `EventType` and `SamplingAxis`). Two terms of one label are told apart: one nested in a schema module adds the module (`description (sw)` beside the top-level `description`), and a top-level one that shares its label with a term of another vocabulary, such as the SANDS slot `x` from InterLex, adds `TVB-O`. `gen-owl` labels a class by its name and writes its title as `dcterms:title`, a document's title, which goes.

    Args:
        g: The parsed T-box, mutated in place.
        view: The LinkML schema with its imports, read for every class's `title`.

    Raises:
        SystemExit: Two top-level terms that only their IRIs tell apart.
    """
    titles = {URIRef(view.get_uri(cls, expand=True)): cls.title for cls in view.all_classes().values() if cls.title}
    properties = {s for t in SLOT_TYPES for s in g.subjects(RDF.type, t)}
    labels, scopes = {}, {}
    for term in properties | set(g.subjects(RDF.type, OWL.Class)):
        if not (isinstance(term, URIRef) and term.startswith(TVBO)):
            continue
        local, _, value = term[len(TVBO) :].partition("#")
        if value:
            name = unquote(value)
            labels[term] = f"{name.replace('_', ' ')} ({phrase(local)})"
        else:
            scopes[term], name = _split_scope(local)
            labels[term] = term_label(name, titles.get(term), prop=term in properties)
        g.remove((term, RDFS.label, None))
        g.remove((term, DCTERMS.title, None))
        g.set((term, SKOS.notation, Literal(name)))
    others = Counter(str(label) for label in g.objects(None, RDFS.label))
    for nested in (True, False):
        taken = others + Counter(labels.values())
        for term, scope in scopes.items():
            if bool(scope) is nested and taken[labels[term]] > 1:
                labels[term] += f" ({scope or 'TVB-O'})"
    taken = others + Counter(labels.values())
    clashes = sorted({label for label in labels.values() if taken[label] > 1})
    if clashes:
        raise SystemExit(f"Terms of TVB-O share the labels {clashes}, though no module tells them apart.")
    for term, label in labels.items():
        g.add((term, RDFS.label, Literal(label)))


def _define_named_classes(g: Graph, view: SchemaView) -> None:
    """Define every TVB-O class that a class of another module names as its `class_uri`, by that class's description.

    `gen-owl` writes a class at the IRI of the module that declares it and links the class it names by `skos:exactMatch` alone: `Backend` of the software schema is `sw:Backend`, an exact match of `tvbo:Backend`. The named class is the one the schema's records are instances of, so it carries the same definition.

    Args:
        g: The parsed T-box, mutated in place.
        view: The LinkML schema with its imports, read for every class's `class_uri` and `description`.
    """
    for cls in view.all_classes().values():
        named = URIRef(view.get_uri(cls, expand=True))
        if cls.description and named.startswith(TVBO) and (None, SKOS.exactMatch, named) in g:
            g.add((named, SKOS.definition, Literal(cls.description.strip())))


def _augment(g: Graph, schema: dict) -> None:
    """Write the §2.3 ontology header into *g* and repair the labels ROBOT report flags on imported terms.

    Args:
        g: The parsed T-box, mutated in place.
        schema: The LinkML schema, read for title, version, licence and provenance.
    """
    legacy = URIRef("https://w3id.org/tvbo.owl.ttl")
    legacy_triples = list(g.triples((legacy, None, None)))
    for t in legacy_triples:
        g.remove(t)

    onto = CANONICAL_IRI
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, RDFS.label, Literal(schema.get("name", "tvb-o-struct"))))
    g.add((onto, DCTERMS.title, Literal(schema.get("title", "The Virtual Brain Ontology — Structural T-box"))))
    if schema.get("description"):
        g.add((onto, DCTERMS.description, Literal(schema["description"])))
    if schema.get("license"):
        g.add((onto, DCTERMS.license, URIRef(schema["license"])))
    version = str(schema.get("version", "0.0.0"))
    g.add((onto, OWL.versionIRI, URIRef(f"https://w3id.org/tvbo/struct/{version}")))
    g.add((onto, OWL.versionInfo, Literal(version)))
    g.add((onto, PAV.version, Literal(version)))

    if schema.get("created_on"):
        g.add((onto, DCTERMS.created, Literal(str(schema["created_on"]), datatype=XSD.date)))
    modified = schema.get("last_updated_on") or schema.get("created_on")
    if not modified:
        raise SystemExit(
            "Schema declares neither `last_updated_on` nor `created_on`, so the "
            "ontology's dcterms:modified would be the build date and the artefact "
            "would differ on every run. Declare one of them."
        )
    g.add((onto, DCTERMS.modified, Literal(str(modified), datatype=XSD.date)))

    for slot, prop in (("created_by", DCTERMS.creator), ("contributors", DCTERMS.contributor)):
        val = schema.get(slot)
        if not val:
            continue
        if isinstance(val, str):
            val = [val]
        for v in val:
            v = str(v)
            if v.startswith(("http://", "https://", "mailto:")):
                g.add((onto, prop, URIRef(v)))
            else:
                g.add((onto, prop, Literal(v)))

    # Hard-coded fallback contributor: the project itself, since the schema does not carry per-author ORCIDs (LinkML's gen-owl rejects bare-string contributor entries, so we inject them here instead).
    g.add((onto, DCTERMS.contributor, Literal("The Virtual Brain Ontology contributors")))
    g.add((onto, DCTERMS.publisher, URIRef("https://www.thevirtualbrain.org/")))

    g.add((onto, RDFS.seeAlso, URIRef("https://w3id.org/tvbo/axioms")))
    g.add((onto, RDFS.seeAlso, URIRef("https://w3id.org/tvbo/abox")))

    # ROBOT report flags `missing_label` on imported externals that LinkML references but does not relabel. Inject minimal `rdfs:label`s based on the IRI local name so downstream tooling has something to display.
    SCHEMA = Namespace("http://schema.org/")
    SKOS_NS = Namespace("http://www.w3.org/2004/02/skos/core#")
    XSD_NS = Namespace("http://www.w3.org/2001/XMLSchema#")
    EXTERNAL_LABELS: list[tuple[URIRef, str]] = [
        (SCHEMA.Book, "Book"),
        (SCHEMA.CreativeWork, "Creative work"),
        (SCHEMA.Report, "Report"),
        (SCHEMA.ScholarlyArticle, "Scholarly article"),
        (SCHEMA.Chapter, "Chapter"),
        (SCHEMA.Thesis, "Thesis"),
        (SKOS_NS.Concept, "SKOS Concept"),
        (XSD_NS.string, "string"),
    ]
    for subj, lbl in EXTERNAL_LABELS:
        if not list(g.objects(subj, RDFS.label)):
            g.add((subj, RDFS.label, Literal(lbl)))

    # Dedupe `rdfs:label` per subject. ROBOT flags `multiple_labels` even when two labels carry the same lexical form but differ only in language tag (e.g. `"CouplingInput"` vs `"CouplingInput"@en`). For external IRIs we are not the source of truth: keep at most one label, deduplicating deterministically. For TVBO IRIs, prefer the language-tagged variant when it has identical lexical form.
    for subj in set(g.subjects(RDFS.label, None)):
        if not isinstance(subj, URIRef):
            continue
        labels = list(g.objects(subj, RDFS.label))
        if len(labels) <= 1:
            continue
        # Group labels by lexical value; if all share the same value, collapse to a single label preferring one with a language tag.
        unique_lex = {str(lbl) for lbl in labels}
        if len(unique_lex) == 1:
            preferred = next((lbl for lbl in labels if isinstance(lbl, Literal) and lbl.language), labels[0])
            for lbl in labels:
                if lbl != preferred:
                    g.remove((subj, RDFS.label, lbl))
            continue
        if str(subj).startswith(str(TVBO)):
            continue  # genuine multiple labels on a TVBO IRI: leave alone
        sorted_labels = sorted({str(lbl) for lbl in labels})
        for lbl in labels:
            g.remove((subj, RDFS.label, lbl))
        g.add((subj, RDFS.label, Literal(sorted_labels[0])))
        for lbl in sorted_labels[1:]:
            g.add((subj, SKOS.altLabel, Literal(lbl)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--schema", type=pathlib.Path, default=SCHEMA)
    ap.add_argument("--input", type=pathlib.Path, required=True, help="The Turtle `gen-owl` wrote for the schema")
    ap.add_argument("--owl", type=pathlib.Path, default=DEFAULT_OWL, help="Where to write the T-box, as RDF/XML")
    args = ap.parse_args()

    schema = yaml.safe_load(args.schema.read_text())
    g = Graph()
    g.parse(args.input, format="turtle")
    g.bind("dcterms", DCTERMS)
    g.bind("pav", PAV)
    g.bind("owl", OWL)
    generator = OwlSchemaGenerator(str(args.schema))
    view = generator.schemaview
    _retype_float_facets(g)
    _equals_string_as_one_of(g, view)
    _patterns_without_anchors(g)
    spellings = {generator._enum_uri(name): list(enum.permissible_values) for name, enum in view.all_enums().items()}
    _one_kind_per_property(g, set(spellings))
    _expressions_match_property_kind(g)
    _collapse_one_member_expressions(g)
    _fillers_match_property_kind(g, spellings)
    _range_holds_in_every_class(g)
    _describe_schemes(g, view)
    _drop_annotation_tags(g)
    _label_terms(g, view)
    _define_named_classes(g, view)
    _augment(g, schema)
    write_canonical(g, args.owl, format="xml")
    print(f"\u2713 Augmented ontology header in {args.owl}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
