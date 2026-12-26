"""The build of the TVB-O ontology: the reproducible writer, the repairs to what `gen-owl` emits, the module descriptions, and what the merged `tvbo.owl` holds."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest
from linkml_runtime.utils.schemaview import SchemaView
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, SKOS, VOID, XSD

import tvbo

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts" / "ontology"

sys.path.insert(0, str(SCRIPTS))

import canonical_ttl  # noqa: E402
import gen_abox  # noqa: E402
import postprocess_struct_owl  # noqa: E402
from _schema import enum_member, term_label  # noqa: E402
from gen_modules import MERGED, describe  # noqa: E402

TVBO = Namespace("https://w3id.org/tvbo/")

PREFIXES = """
@prefix dcterms: <http://purl.org/dc/terms/> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix tvbo: <https://w3id.org/tvbo/> .
"""

OPEN_ENUM_SLOT = """
tvbo:UnitEnum a owl:Class .
tvbo:unit a owl:DatatypeProperty ;
    rdfs:range [ a rdfs:Datatype ; owl:unionOf ( tvbo:UnitEnum {datatypes} ) ] .
tvbo:Parameter a owl:Class ;
    rdfs:subClassOf [ a owl:Restriction ; owl:onProperty tvbo:unit ; owl:allValuesFrom [ a rdfs:Datatype ; owl:unionOf ( tvbo:UnitEnum {datatypes} ) ] ] .
"""


def _parse(body: str) -> Graph:
    """The graph of the Turtle *body*, written with the prefixes of `PREFIXES`."""
    return Graph().parse(data=PREFIXES + body, format="turtle")


def _individuals(*rows: tuple[str, URIRef, str]) -> Graph:
    """A graph of A-box individuals, each given by its IRI after `tvbo:`, its class and its label."""
    g = Graph()
    for local, cls, label in rows:
        g.add((TVBO[local], RDF.type, OWL.NamedIndividual))
        g.add((TVBO[local], RDF.type, cls))
        g.add((TVBO[local], RDFS.label, Literal(label)))
    return g


@pytest.fixture(scope="module")
def merged() -> Graph:
    return Graph().parse(REPO / "ontology" / "tvbo.owl", format="xml")


@pytest.fixture(scope="module")
def schema() -> SchemaView:
    return SchemaView(str(REPO / "schema" / "tvbo_datamodel.yaml"))


def test_rdf_xml_is_written_the_same_under_every_hash_seed(tmp_path):
    source = tmp_path / "source.ttl"
    source.write_text(
        PREFIXES
        + OPEN_ENUM_SLOT.format(datatypes="xsd:string")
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


def _reduced(body: str) -> Graph:
    """The graph of the Turtle *body* after the repairs that narrow every mixed expression to its property's kind."""
    g = _parse(body)
    postprocess_struct_owl._expressions_match_property_kind(g)
    postprocess_struct_owl._collapse_one_member_expressions(g)
    return g


def test_a_slot_open_beyond_an_enum_ranges_over_its_one_datatype():
    g = _reduced(OPEN_ENUM_SLOT.format(datatypes="xsd:string"))

    assert list(g.objects(TVBO.unit, RDFS.range)) == [XSD.string]
    assert list(g.objects(None, OWL.allValuesFrom)) == [XSD.string]
    assert list(g.objects(TVBO.unit, RDFS.seeAlso)) == [TVBO.UnitEnum]
    assert not list(g.triples((None, OWL.unionOf, None))) and not list(g.triples((None, RDF.first, None)))


def test_a_slot_open_beyond_an_enum_keeps_a_union_of_several_datatypes():
    g = _reduced(OPEN_ENUM_SLOT.format(datatypes="xsd:string xsd:integer"))

    unions = [list(g.items(members)) for members in g.objects(None, OWL.unionOf)]
    assert unions == [[XSD.string, XSD.integer]] * 2
    assert {g.value(node, RDF.type) for node in g.subjects(OWL.unionOf, None)} == {RDFS.Datatype}


def test_an_object_property_written_as_a_class_or_its_shorthand_ranges_over_the_class():
    """`range: ScalarValue` with `any_of: [integer, string]` is a ScalarValue or its shorthand, which `gen-owl` writes as an intersection holding a union of datatypes."""
    g = _reduced(
        """
        tvbo:n_parallel a owl:ObjectProperty .
        tvbo:coupling a owl:ObjectProperty .
        tvbo:Exploration rdfs:subClassOf [ a owl:Restriction ; owl:onProperty tvbo:n_parallel ;
            owl:allValuesFrom [ owl:intersectionOf ( [ a rdfs:Datatype ; owl:unionOf ( xsd:integer xsd:string ) ] tvbo:ScalarValue ) ] ] .
        tvbo:Edge rdfs:subClassOf [ a owl:Restriction ; owl:onProperty tvbo:coupling ;
            owl:allValuesFrom [ owl:unionOf ( xsd:string tvbo:Coupling ) ] ] .
        """
    )

    assert sorted(g.objects(None, OWL.allValuesFrom)) == [TVBO.Coupling, TVBO.ScalarValue]
    assert not list(g.triples((None, RDF.first, None)))


def test_a_mixed_expression_held_by_no_property_of_one_kind_stops_the_build():
    with pytest.raises(SystemExit):
        _reduced(OPEN_ENUM_SLOT.format(datatypes="xsd:string").replace("owl:DatatypeProperty", "owl:Class"))


def test_a_property_declared_of_both_kinds_is_an_object_property_where_a_class_but_an_enum_ranges_it():
    g = _parse(
        """
        tvbo:atlas a owl:ObjectProperty, owl:DatatypeProperty .
        tvbo:format a owl:ObjectProperty, owl:DatatypeProperty .
        tvbo:Network rdfs:subClassOf [ a owl:Restriction ; owl:onProperty tvbo:atlas ; owl:allValuesFrom tvbo:BrainAtlas ] .
        tvbo:Figure rdfs:subClassOf [ a owl:Restriction ; owl:onProperty tvbo:atlas ; owl:allValuesFrom xsd:string ] .
        tvbo:Matrix rdfs:subClassOf [ a owl:Restriction ; owl:onProperty tvbo:format ; owl:allValuesFrom tvbo:SparseFormat ] .
        tvbo:Plot rdfs:subClassOf [ a owl:Restriction ; owl:onProperty tvbo:format ; owl:allValuesFrom xsd:string ] .
        """
    )

    postprocess_struct_owl._one_kind_per_property(g, {TVBO.SparseFormat})

    assert set(g.objects(TVBO.atlas, RDF.type)) == {OWL.ObjectProperty}
    assert set(g.objects(TVBO["format"], RDF.type)) == {OWL.DatatypeProperty}


def test_an_object_property_keeps_no_restriction_to_a_datatype():
    g = _parse(
        """
        tvbo:realises a owl:ObjectProperty .
        tvbo:version a owl:DatatypeProperty .
        tvbo:Interface rdfs:subClassOf
            [ a owl:Restriction ; owl:onProperty tvbo:realises ; owl:allValuesFrom xsd:anyURI ],
            [ a owl:Restriction ; owl:onProperty tvbo:realises ; owl:minCardinality 0 ],
            [ a owl:Restriction ; owl:onProperty tvbo:version ; owl:allValuesFrom xsd:string ] .
        """
    )

    postprocess_struct_owl._fillers_match_property_kind(g, {})

    assert sorted(g.value(restriction, OWL.onProperty) for restriction in g.objects(TVBO.Interface, RDFS.subClassOf)) == [
        TVBO.realises,
        TVBO.version,
    ]
    assert list(g.objects(None, OWL.allValuesFrom)) == [XSD.string]


def test_a_datatype_property_restricted_to_an_enum_takes_the_spellings_of_its_values():
    g = _parse(
        """
        tvbo:mode a owl:DatatypeProperty .
        tvbo:Selection rdfs:subClassOf [ a owl:Restriction ; owl:onProperty tvbo:mode ; owl:allValuesFrom tvbo:SelectionMode ] .
        """
    )

    postprocess_struct_owl._fillers_match_property_kind(g, {TVBO.SelectionMode: ["max", "min"]})

    (filler,) = g.objects(None, OWL.allValuesFrom)
    assert g.value(filler, RDF.type) == RDFS.Datatype
    assert list(g.items(g.value(filler, OWL.oneOf))) == [Literal("max"), Literal("min")]
    assert list(g.objects(TVBO.mode, RDFS.seeAlso)) == [TVBO.SelectionMode]


def test_a_property_keeps_its_range_only_where_every_class_stays_within_it():
    g = _parse(
        """
        tvbo:id a owl:DatatypeProperty ; rdfs:range xsd:integer .
        tvbo:source a owl:ObjectProperty ; rdfs:range tvbo:Exploration .
        tvbo:AnalysisExploration rdfs:subClassOf tvbo:Exploration .
        tvbo:Node rdfs:subClassOf
            [ a owl:Restriction ; owl:onProperty tvbo:id ; owl:allValuesFrom xsd:integer ],
            [ a owl:Restriction ; owl:onProperty tvbo:source ; owl:allValuesFrom tvbo:AnalysisExploration ] .
        tvbo:ReplicationTarget rdfs:subClassOf
            [ a owl:Restriction ; owl:onProperty tvbo:id ; owl:allValuesFrom xsd:string ] .
        """
    )

    postprocess_struct_owl._range_holds_in_every_class(g)

    assert not set(g.objects(TVBO.id, RDFS.range))
    assert set(g.objects(TVBO.source, RDFS.range)) == {TVBO.Exploration}
    assert set(g.objects(None, OWL.allValuesFrom)) == {XSD.integer, XSD.string, TVBO.AnalysisExploration}


def test_a_range_by_pattern_holds_the_values_and_the_pattern_its_classes_state():
    pattern = '[ a rdfs:Datatype ; owl:onDatatype xsd:string ; owl:withRestrictions ( [ xsd:pattern "^tvbo:[A-Z][a-z]*$" ] ) ]'
    g = _parse(
        f"""
        tvbo:tvbo_class a owl:DatatypeProperty ; rdfs:range {pattern} .
        tvbo:Document rdfs:subClassOf [ a owl:Restriction ; owl:onProperty tvbo:tvbo_class ; owl:allValuesFrom {pattern} ] .
        tvbo:Network rdfs:subClassOf
            [ a owl:Restriction ; owl:onProperty tvbo:tvbo_class ; owl:allValuesFrom [ a rdfs:Datatype ; owl:oneOf ( "tvbo:Network" ) ] ] .
        """
    )

    postprocess_struct_owl._patterns_without_anchors(g)
    postprocess_struct_owl._range_holds_in_every_class(g)

    assert len(set(g.objects(TVBO.tvbo_class, RDFS.range))) == 1
    assert set(g.objects(None, XSD.pattern)) == {Literal("tvbo:[A-Z][a-z]*")}


def test_the_merged_ontology_states_no_anchored_pattern(merged):
    patterns = [str(pattern) for pattern in merged.objects(None, XSD.pattern)]
    assert patterns
    assert not [pattern for pattern in patterns if pattern.startswith("^") or pattern.endswith("$")]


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


LABELLED_TERMS = """
tvbo:Dynamics a owl:Class ; rdfs:label "Dynamics" ; dcterms:title "DynamicalSystem" .
tvbo:SimulationExperiment a owl:Class .
tvbo:DBSProtocol a owl:Class .
tvbo:model_type a owl:ObjectProperty ; rdfs:label "model_type" .
<https://w3id.org/tvbo/ModelType#neural_mass> a owl:Class ; rdfs:label "neural_mass" .
<https://w3id.org/tvbo/Corner#lower%20left> a owl:Class .
tvbo:description a owl:DatatypeProperty .
<https://w3id.org/tvbo/sw/description> a owl:DatatypeProperty .
tvbo:x a owl:DatatypeProperty .
<http://uri.interlex.org/tgbugs/uris/readable/x> a owl:DatatypeProperty ; rdfs:label "x" .
"""


def _titled_schema(tmp_path: Path) -> SchemaView:
    schema = tmp_path / "schema.yaml"
    schema.write_text(
        "id: https://w3id.org/tvbo/schema/example\nname: example\nprefixes:\n  tvbo: https://w3id.org/tvbo/\ndefault_prefix: tvbo\nclasses:\n  Dynamics:\n    title: DynamicalSystem\n  Network: {}\n"
    )
    return SchemaView(str(schema))


def test_every_term_is_labelled_in_words_and_keeps_its_name_as_its_notation(tmp_path):
    g = _parse(LABELLED_TERMS)

    postprocess_struct_owl._label_terms(g, _titled_schema(tmp_path))

    assert {
        term[len(TVBO) :]: (str(g.value(term, RDFS.label)), str(g.value(term, SKOS.notation)))
        for term in set(g.subjects(RDF.type, None))
        if term.startswith(TVBO)
    } == {
        "Dynamics": ("Dynamical system", "Dynamics"),
        "SimulationExperiment": ("Simulation experiment", "SimulationExperiment"),
        "DBSProtocol": ("DBS protocol", "DBSProtocol"),
        "model_type": ("model type", "model_type"),
        "ModelType#neural_mass": ("neural mass (model type)", "neural_mass"),
        "Corner#lower%20left": ("lower left (corner)", "lower left"),
        "description": ("description", "description"),
        "sw/description": ("description (sw)", "description"),
        "x": ("x (TVB-O)", "x"),
    }
    assert (TVBO.Dynamics, DCTERMS.title, None) not in g


def test_two_top_level_terms_of_one_label_stop_the_build(tmp_path):
    g = _parse(LABELLED_TERMS + "tvbo:modelType a owl:DatatypeProperty .\n")

    with pytest.raises(SystemExit):
        postprocess_struct_owl._label_terms(g, _titled_schema(tmp_path))


def test_a_record_that_shares_its_label_adds_its_class():
    """Two records of one name in different collections, and a record named like a schema term, are told apart by their class; a record of a label of its own keeps it."""
    g = _individuals(
        ("coupling_functions/Linear", TVBO.Coupling, "Linear"),
        ("models/Linear", TVBO.Dynamics, "Linear"),
        ("themes/default", TVBO.Theme, "default"),
        ("models/JansenRit", TVBO.Dynamics, "JansenRit"),
    )

    gen_abox._distinguish_shared_labels(g)

    assert {str(s)[len(TVBO) :]: str(label) for s, label in g.subject_objects(RDFS.label)} == {
        "coupling_functions/Linear": "Linear (coupling)",
        "models/Linear": "Linear (dynamical system)",
        "themes/default": "default (theme)",
        "models/JansenRit": "JansenRit",
    }


def test_two_records_of_one_label_and_one_class_stop_the_build():
    g = _individuals(
        *(
            (local, TVBO.Parameter, "a (Linear parameter)")
            for local in ("models/Linear/parameters/a", "coupling_functions/Linear/parameters/a")
        )
    )

    with pytest.raises(SystemExit):
        gen_abox._distinguish_shared_labels(g)


def test_the_unit_facts_describe_each_unit_by_the_iri_of_its_enum_value(schema):
    """One IRI per unit: its QUDT unit where QUDT publishes one, its `UnitEnum` value otherwise, as the T-box and the A-box name it."""
    units = Graph().parse(REPO / "ontology" / "tvb-o-units.ttl")

    assert set(units.subjects(RDF.type, URIRef("http://qudt.org/schema/qudt/Unit"))) == {
        enum_member("UnitEnum", value) for value in schema.get_enum("UnitEnum").permissible_values
    }


def test_every_model_type_has_one_class_the_reasoner_files_its_records_under(schema):
    """`tvb-o-axioms.ttl` writes one class per `ModelType` value, with the axiom that a `Dynamics` of that `model_type` is of the class; a value without one would leave its records unfiled."""
    axioms = Graph().parse(REPO / "ontology" / "tvb-o-axioms.ttl")
    restricted = [axioms.value(r, OWL.hasValue) for r in axioms.subjects(OWL.onProperty, TVBO.model_type)]

    assert sorted(restricted) == sorted(
        enum_member("ModelType", value) for value in schema.get_enum("ModelType").permissible_values
    )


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
        URIRef(schema.get_uri(cls, expand=True)): Literal(term_label(name, cls.title))
        for name, cls in schema.all_classes().items()
        if cls.title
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
    for path in ("ontology/tvbo.owl", "tvbo/explore/ontology/data/tvbo.owl"):
        assert "org.semanticweb.owlapi/error" not in (REPO / path).read_text(encoding="utf-8")


def test_the_merged_ontology_states_the_version_of_the_package_it_ships_in(merged):
    """`make gen-merged` reads the version from the package, and `scripts/release.sh` runs it after raising that version."""
    ontology = URIRef("https://w3id.org/tvbo/tvbo.owl")

    assert str(merged.value(ontology, OWL.versionInfo)) == tvbo.__version__
    assert str(merged.value(ontology, OWL.versionIRI)) == f"https://w3id.org/tvbo/{tvbo.__version__}/tvbo.owl"
    assert (REPO / "tvbo/explore/ontology/data/tvbo.owl").read_bytes() == (REPO / "ontology/tvbo.owl").read_bytes()


def test_the_merged_ontology_describes_every_iri_of_its_namespace_that_it_mentions(merged):
    """A described IRI has a statement beyond its declaration, which the OWL API writes for any IRI it meets. A file of a release, such as the version IRI, is the one kind of IRI the ontology names without describing: it resolves to the file."""
    declaration = {RDF.type, RDFS.isDefinedBy}
    mentioned = {o for o in merged.objects() if isinstance(o, URIRef) and o.startswith(str(TVBO).rstrip("/"))}

    assert {
        str(iri) for iri in mentioned if not PurePosixPath(iri).suffix and not set(merged.predicates(iri)) - declaration
    } == set()


def test_every_property_of_the_merged_ontology_is_of_one_kind_and_every_value_of_that_kind(merged):
    """OWL 2 DL holds a property to one kind: an object property links to an IRI, a datatype property holds a literal, and a datatype is no class. `make gen-merged` checks the whole profile with ROBOT; these are the parts OWLAPI repairs by punning, which spreads from one term to every property restricted to it."""
    object_properties = set(merged.subjects(RDF.type, OWL.ObjectProperty))
    datatype_properties = set(merged.subjects(RDF.type, OWL.DatatypeProperty))
    wrong = {
        str(p)
        for _, p, o in merged
        if (p in object_properties and isinstance(o, Literal)) or (p in datatype_properties and not isinstance(o, Literal))
    }

    assert object_properties & datatype_properties == set()
    assert wrong == set()
    assert {str(c) for c in merged.subjects(RDF.type, OWL.Class) if c in XSD} == set()


def test_no_two_terms_of_the_merged_ontology_share_a_label_and_none_has_two(merged):
    """ROBOT's `duplicate_label` and `multiple_labels` rules, which `make gen-merged` fails on, checked on the committed file: a label is compared with its language tag, as ROBOT compares it."""
    holders: dict[Literal, set] = {}
    for subject, label in merged.subject_objects(RDFS.label):
        holders.setdefault(label, set()).add(subject)

    assert {str(label): sorted(map(str, subjects)) for label, subjects in holders.items() if len(subjects) > 1} == {}
    assert {str(s) for s in set(merged.subjects(RDFS.label)) if len(set(merged.objects(s, RDFS.label))) > 1} == set()


def test_no_term_of_the_merged_ontology_has_two_display_names(merged):
    """A record's display name comes from its YAML `label:` or from `tvb-o-axioms.ttl`, never from both: two `skos:prefLabel`s, even one tagged `@en` and one untagged, would show a reader two names."""
    assert {str(s) for s in set(merged.subjects(SKOS.prefLabel)) if len(set(merged.objects(s, SKOS.prefLabel))) > 1} == set()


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
