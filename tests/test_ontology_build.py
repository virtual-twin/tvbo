"""The build of the TVB-O ontology: the reproducible writer, the repairs to what `gen-owl` emits, the module descriptions, and what the merged `tvbo.owl` holds."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest
from linkml_runtime.utils.schemaview import SchemaView
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, SKOS, VOID, XSD

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts" / "ontology"

sys.path.insert(0, str(SCRIPTS))

import canonical_ttl  # noqa: E402
import gen_abox  # noqa: E402
import postprocess_struct_owl  # noqa: E402
from gen_modules import MERGED, describe  # noqa: E402

TVBO = Namespace("https://w3id.org/tvbo/")

OPEN_ENUM_SLOT = """
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix tvbo: <https://w3id.org/tvbo/> .

tvbo:UnitEnum a owl:Class .
tvbo:unit a owl:DatatypeProperty ;
    rdfs:range [ a rdfs:Datatype ; owl:unionOf ( tvbo:UnitEnum {datatypes} ) ] .
tvbo:Parameter a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty tvbo:unit ; owl:allValuesFrom [ a rdfs:Datatype ; owl:unionOf ( tvbo:UnitEnum {datatypes} ) ] ] .
"""


@pytest.fixture(scope="module")
def merged() -> Graph:
    return Graph().parse(REPO / "ontology" / "tvbo.owl", format="xml")


@pytest.fixture(scope="module")
def schema() -> SchemaView:
    return SchemaView(str(REPO / "schema" / "tvbo_datamodel.yaml"))


def test_rdf_xml_is_written_the_same_under_every_hash_seed(tmp_path):
    source = tmp_path / "source.ttl"
    source.write_text(
        OPEN_ENUM_SLOT.format(datatypes="xsd:string")
        + "".join(
            f"tvbo:C{i} a owl:Class ; rdfs:label 'C{i}', 'c{i}' ; <http://unbound{i % 5}.example/p> 1, 1.0 .\n"
            for i in range(40)
        )
    )
    program = f"import sys; sys.path.insert(0, {str(SCRIPTS)!r}); from canonical_ttl import write_canonical; from rdflib import Graph; write_canonical(Graph().parse({str(source)!r}), sys.argv[1], format='xml')"
    written = []
    for seed in ("1", "2", "3"):
        target = tmp_path / f"{seed}.owl"
        subprocess.run([sys.executable, "-c", program, str(target)], check=True, env={"PYTHONHASHSEED": seed})
        written.append(target.read_bytes())

    assert len(set(written)) == 1
    assert set(canonical_ttl.canonicalize(Graph().parse(data=written[0], format="xml"))) == set(
        canonical_ttl.canonicalize(Graph().parse(source))
    )


def test_a_slot_open_beyond_an_enum_ranges_over_its_one_datatype():
    g = Graph().parse(data=OPEN_ENUM_SLOT.format(datatypes="xsd:string"), format="turtle")

    postprocess_struct_owl._data_ranges_hold_no_enum(g, {TVBO.UnitEnum})

    assert list(g.objects(TVBO.unit, RDFS.range)) == [XSD.string]
    assert list(g.objects(None, OWL.allValuesFrom)) == [XSD.string]
    assert list(g.objects(TVBO.unit, RDFS.seeAlso)) == [TVBO.UnitEnum]
    assert not list(g.triples((None, OWL.unionOf, None))) and not list(g.triples((None, RDF.first, None)))


def test_a_slot_open_beyond_an_enum_keeps_a_union_of_several_datatypes():
    g = Graph().parse(data=OPEN_ENUM_SLOT.format(datatypes="xsd:string xsd:integer"), format="turtle")

    postprocess_struct_owl._data_ranges_hold_no_enum(g, {TVBO.UnitEnum})

    unions = [list(g.items(members)) for members in g.objects(None, OWL.unionOf)]
    assert unions == [[XSD.string, XSD.integer]] * 2


def test_a_union_of_a_datatype_and_a_class_that_is_no_enum_stays_as_written():
    g = Graph().parse(data=OPEN_ENUM_SLOT.format(datatypes="xsd:string"), format="turtle")
    written = set(g)

    postprocess_struct_owl._data_ranges_hold_no_enum(g, {TVBO.ModelType})

    assert set(g) == written


def test_an_object_property_keeps_no_restriction_to_a_datatype():
    g = Graph().parse(
        data="""
        @prefix owl: <http://www.w3.org/2002/07/owl#> .
        @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
        @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
        @prefix tvbo: <https://w3id.org/tvbo/> .

        tvbo:realises a owl:ObjectProperty .
        tvbo:version a owl:DatatypeProperty .
        tvbo:Interface rdfs:subClassOf
            [ a owl:Restriction ; owl:onProperty tvbo:realises ; owl:allValuesFrom xsd:anyURI ],
            [ a owl:Restriction ; owl:onProperty tvbo:realises ; owl:minCardinality 0 ],
            [ a owl:Restriction ; owl:onProperty tvbo:version ; owl:allValuesFrom xsd:string ] .
        """,
        format="turtle",
    )

    postprocess_struct_owl._only_datatype_properties_take_a_datatype_filler(g)

    assert sorted(g.value(restriction, OWL.onProperty) for restriction in g.objects(TVBO.Interface, RDFS.subClassOf)) == [
        TVBO.realises,
        TVBO.version,
    ]
    assert list(g.objects(None, OWL.allValuesFrom)) == [XSD.string]


def test_the_a_box_names_an_enum_value_by_the_iri_gen_owl_declares_for_it():
    """An enum of an imported module is named in the root schema's namespace, as `gen-owl` names it, and a value with a `meaning` by that meaning."""
    assert gen_abox.enum_value("SoftwareInterface", "kind", "call") == TVBO["InterfaceKind#call"]
    assert gen_abox.enum_value("Dynamics", "model_type", "neural_mass") == TVBO["ModelType#neural_mass"]
    assert gen_abox.enum_value("Network", "time_unit", "ms") == URIRef("http://qudt.org/vocab/unit/MilliSEC")
    with pytest.raises(ValueError):
        gen_abox.enum_value("Dynamics", "model_type", "no_such_type")


def test_a_schema_module_of_the_namespace_is_described_as_a_concept_scheme(tmp_path):
    (tmp_path / "module.yaml").write_text(
        "id: https://w3id.org/tvbo/schema/example\nname: example\ntitle: Example module\ndescription: What the module holds.\n"
    )
    schema = tmp_path / "root.yaml"
    schema.write_text("id: https://w3id.org/tvbo/schema/root\nname: root\nimports:\n  - module\n")
    foreign = URIRef("https://example.org/scheme")
    g = Graph()
    g.add((TVBO.Example, SKOS.inScheme, TVBO["schema/example"]))
    g.add((TVBO.other, SKOS.inScheme, foreign))

    postprocess_struct_owl._describe_schemes(g, SchemaView(str(schema)))

    assert set(g.predicate_objects(TVBO["schema/example"])) == {
        (RDF.type, SKOS.ConceptScheme),
        (RDFS.label, Literal("Example module")),
        (SKOS.definition, Literal("What the module holds.")),
    }
    assert not list(g.predicate_objects(foreign))


def test_a_class_with_a_title_is_named_by_it_and_keeps_its_name_as_a_synonym(tmp_path):
    schema = tmp_path / "schema.yaml"
    schema.write_text(
        "id: https://w3id.org/tvbo/schema/example\nname: example\nprefixes:\n  tvbo: https://w3id.org/tvbo/\ndefault_prefix: tvbo\nclasses:\n  Dynamics:\n    title: DynamicalSystem\n  Network: {}\n"
    )
    g = Graph()
    g.add((TVBO.Dynamics, RDFS.label, Literal("Dynamics")))
    g.add((TVBO.Dynamics, DCTERMS.title, Literal("DynamicalSystem")))
    g.add((TVBO.Network, RDFS.label, Literal("Network")))

    postprocess_struct_owl._name_classes_by_title(g, SchemaView(str(schema)))

    assert set(g.predicate_objects(TVBO.Dynamics)) == {
        (RDFS.label, Literal("DynamicalSystem")),
        (SKOS.prefLabel, Literal("DynamicalSystem")),
        (SKOS.altLabel, Literal("Dynamics")),
    }
    assert set(g.predicate_objects(TVBO.Network)) == {(RDFS.label, Literal("Network"))}


def test_the_merged_ontology_defines_every_class_the_schema_names_in_its_namespace(merged, schema):
    terms = {name: URIRef(schema.get_uri(cls, expand=True)) for name, cls in schema.all_classes().items()}
    undefined = [name for name, term in terms.items() if term.startswith(TVBO) and (term, SKOS.definition, None) not in merged]
    assert not undefined


@pytest.mark.parametrize("slot", ["sheet", "range"])
def test_a_slot_classes_word_in_their_own_way_is_defined_by_its_one_schema_description(merged, schema, slot):
    """`TableVariable` and `TableIndex` share `sheet` and `range`, each wording them for itself in its `slot_usage`; the ontology defines the slot by the description the schema gives it once, in the TVB-O scheme."""
    assert set(merged.objects(TVBO[slot], SKOS.definition)) == {Literal(schema.schema.slots[slot].description)}
    assert (TVBO[slot], SKOS.inScheme, URIRef(str(TVBO).rstrip("/"))) in merged


def test_the_merged_ontology_labels_a_class_with_a_title_by_the_title_alone(merged, schema):
    titled = {
        URIRef(schema.get_uri(cls, expand=True)): Literal(cls.title) for cls in schema.all_classes().values() if cls.title
    }
    assert titled
    assert {term: set(merged.objects(term, RDFS.label)) for term in titled} == {
        term: {title} for term, title in titled.items()
    }


def test_a_module_header_becomes_the_description_of_a_part_of_the_merged_ontology(tmp_path):
    module = tmp_path / "module.ttl"
    module.write_text(
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n@prefix dcterms: <http://purl.org/dc/terms/> .\n"
        '<https://w3id.org/tvbo/example> a owl:Ontology ; owl:versionInfo "1" ; dcterms:title "Example" ; dcterms:rights "Third-party notice." .\n'
    )

    described = describe([module])

    assert set(described.predicate_objects(TVBO.example)) == {
        (RDF.type, VOID.Dataset),
        (DCTERMS.isPartOf, MERGED),
        (DCTERMS.title, Literal("Example")),
        (DCTERMS.rights, Literal("Third-party notice.")),
        (RDFS.label, Literal("Example")),
    }


def test_the_merged_ontology_holds_no_term_the_owl_api_minted_for_a_parse_error():
    for path in ("ontology/tvbo.owl", "tvbo/data/ontology/tvbo.owl"):
        assert "org.semanticweb.owlapi/error" not in (REPO / path).read_text(encoding="utf-8")


def test_the_merged_ontology_describes_every_iri_of_its_namespace_that_it_mentions(merged):
    """A described IRI has a statement beyond its declaration, which the OWL API writes for any IRI it meets. A file of a release, such as the version IRI, is the one kind of IRI the ontology names without describing: it resolves to the file."""
    declaration = {RDF.type, RDFS.isDefinedBy}
    mentioned = {o for o in merged.objects() if isinstance(o, URIRef) and o.startswith(str(TVBO).rstrip("/"))}

    assert {
        str(iri) for iri in mentioned if not PurePosixPath(iri).suffix and not set(merged.predicates(iri)) - declaration
    } == set()


def test_every_value_in_the_merged_ontology_is_of_the_kind_its_property_declares(merged):
    """An object property links to an IRI and a datatype property holds a literal; a property the schema declares as both is left to the schema."""
    object_properties = set(merged.subjects(RDF.type, OWL.ObjectProperty))
    datatype_properties = set(merged.subjects(RDF.type, OWL.DatatypeProperty))
    only_object, only_datatype = object_properties - datatype_properties, datatype_properties - object_properties
    wrong = {
        str(p)
        for _, p, o in merged
        if (p in only_object and isinstance(o, Literal)) or (p in only_datatype and not isinstance(o, Literal))
    }

    assert wrong == set()


def test_no_module_or_scheme_of_the_merged_ontology_is_also_a_term(merged):
    parts = set(merged.subjects(RDF.type, VOID.Dataset)) | set(merged.subjects(RDF.type, SKOS.ConceptScheme))
    kinds = {VOID.Dataset, SKOS.ConceptScheme, OWL.NamedIndividual}

    assert parts
    assert {str(part): sorted(other) for part in parts if (other := set(merged.objects(part, RDF.type)) - kinds)} == {}


@pytest.mark.parametrize("path", sorted((REPO / "ontology").glob("tvb-o-*.ttl")), ids=lambda p: p.name)
def test_the_merged_ontology_describes_the_module_each_source_file_declares(path: Path, merged):
    for header in Graph().parse(path, format="turtle").subjects(RDF.type, OWL.Ontology):
        assert (header, RDF.type, VOID.Dataset) in merged and (header, DCTERMS.isPartOf, MERGED) in merged
        assert merged.value(header, RDFS.label)
