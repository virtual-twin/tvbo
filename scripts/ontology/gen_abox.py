"""A-box generator for TVB-O.

Reads YAML records under `tvbo/explore/database/` and emits Turtle with one `owl:NamedIndividual` per database entry, typed by the corresponding LinkML class IRI from the T-box (`ontology/tvb-o-struct.owl`). It supersedes the legacy `tvbo/explore/ontology/data/tvb-o.owl` A-box, in which ~1300 entities were wrongly typed as `owl:Class`.

Output: `ontology/tvb-o-data.ttl` (structural KG) plus `ontology/tvb-o-biology.ttl` (the `tvbo:surrogate_of` grounding links to terms of other vocabularies, such as GO, UBERON, LOINC or SNOMED CT, split out so they can be maintained separately). Every namespace is the one the schema declares for its prefix.

Each model under `models/` emits:
  - the Dynamics individual itself
  - one Parameter individual per `parameters[*]`
  - one StateVariable individual per `state_variables[*]`
  - groundings as `tvbo:surrogate_of` object-property links on parameter/state-variable

Every other database folder is emitted by `emit_generic_record` from the folder-to-class mapping in `GENERIC_FOLDER_TYPES`, reusing the same nested emitters. Every record is minted at `tvbo:<folder>/<file stem>` (`tvbo.explore.database.record_iri`), one filed in a subfolder (`models/julia/`, `experiments/neuroml/`) too.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from collections import Counter, defaultdict

import yaml
from _bib import load_bib_records, sanitize_citekey
from _schema import enum_member, owl_generator, phrase, schema_labels
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS

from tvbo.explore import database as registry
from tvbo.specify.datamodel.dialect import expand_curie, schema_namespaces

ROOT = pathlib.Path(__file__).resolve().parents[2]
DB = ROOT / "tvbo" / "explore" / "database"

TVBO, TVBO_SW, DCTERMS, OBOINOWL, SCHEMA, ATOM = (
    Namespace(schema_namespaces()[prefix]) for prefix in ("tvbo", "tvbo_sw", "dcterms", "oboInOwl", "schema", "atom")
)
"""`ATOM` is the InterLex namespace under which the struct OWL exposes the SANDS classes and slots imported from openMINDS via `schema/SANDS.yaml` (its `default_prefix`). Atlas and coordinate-space individuals are typed against those T-box classes and described by those slots; no `tvbo:*` term is minted for them."""


def enum_value(cls: str, slot: str, value) -> URIRef:
    """The IRI the schema ontology declares for *value* of the enum that *slot* of *cls* ranges over: the value's `meaning` where the schema gives one, the enum's IRI with the value as fragment otherwise.

    An enum-ranged slot is an object property, so its value is this IRI and never the value's text. The IRI comes from the generator `gen-owl` runs, so the A-box names the individual the T-box declares.
    """
    return enum_member(owl_generator().schemaview.induced_slot(slot, cls).range, value)


def safe_local(name: str) -> str:
    return name.replace(" ", "_")


def record_iri(folder: str, path: pathlib.Path) -> URIRef:
    """The individual of the record *path* files in *folder*, at the IRI :func:`tvbo.explore.database.record_iri` gives it."""
    return URIRef(expand_curie(registry.record_iri(folder, path)))


def _study_iri(citekey: str) -> URIRef:
    return URIRef(f"{TVBO}studies/{safe_local(citekey)}")


# Lookup-side normalisation so `references:` strings in yaml files match the sanitised study filenames. Shared with bib_to_studies via _bib.sanitize_citekey.
_norm_citekey = sanitize_citekey


# Populated lazily by `build_graph` after scanning `studies/`. Used by emit_model and emit_generic_record to back-link `references:` strings.
_STUDY_CITEKEYS: set[str] = set()
# Case-folded -> canonical map so e.g. `Fitzhugh1961` resolves to the study individual built from `FitzHugh1961.yaml`.
_STUDY_CITEKEYS_CI: dict[str, str] = {}
# citekey -> full bibliographic record resolved from references.bib. Back-fills the slim study yaml pointers so the A-box stays rich without duplicating bib metadata into the yaml. Populated by `build_graph`.
_STUDY_BIB: dict[str, dict] = {}


def _resolve_study(citekey: str) -> str | None:
    """Return the canonical study citekey for `citekey`, or None."""
    if citekey in _STUDY_CITEKEYS:
        return citekey
    return _STUDY_CITEKEYS_CI.get(citekey.lower())


# Reusable emitters parametrised by parent IRI.


def _add_groundings(g: Graph, iri: URIRef, data: dict) -> None:
    """Link `iri` to every CURIE in `data["grounding"]` under two complementary vocabularies.

    `tvbo:surrogate_of` is the semantic, reasoner-visible relation defined in `tvb-o-axioms.ttl`, meaning "X is a surrogate of Y". `oboInOwl:hasDbXref` is the OBO cross-reference convention, kept for interoperability with GO/OBO tooling. A CURIE whose prefix no schema module declares raises `ValueError`, so a mistyped prefix cannot drop a grounding unseen.
    """
    for cur in data.get("grounding") or []:
        u = _known_curie(cur, iri, "grounding")
        g.add((iri, TVBO.surrogate_of, u))
        g.add((iri, OBOINOWL.hasDbXref, u))


def _known_curie(curie, iri: URIRef, slot: str) -> URIRef:
    """*curie*, which *iri* names in *slot*, expanded by the prefix the schema declares for it; a prefix no schema module declares raises `ValueError`."""
    try:
        return URIRef(expand_curie(str(curie)))
    except ValueError as err:
        raise ValueError(f"{iri}: {slot} {err}") from None


def _add_equation(g: Graph, iri: URIRef, data: dict) -> None:
    eq = data.get("equation")
    if not isinstance(eq, dict):
        return
    if eq.get("rhs"):
        g.add((iri, TVBO.rhs, Literal(eq["rhs"])))
    if eq.get("lhs"):
        g.add((iri, TVBO.lhs, Literal(eq["lhs"])))


def _scoped_label(parent_iri: URIRef, symbol: str, category: str) -> str:
    """Return `"<symbol> (<parent_local> <category>)"` to keep `rdfs:label` unique across models. Avoids ROBOT `duplicate_label` ERRORs caused by bare per-model symbols (e.g. `y1`, `x_i`) colliding across dynamics."""
    parent_local = str(parent_iri).rsplit("/", 1)[-1]
    return f"{symbol} ({parent_local} {category})"


def emit_parameter(g: Graph, parent_iri: URIRef, key: str, p: dict) -> None:
    iri = URIRef(f"{parent_iri}/parameters/{safe_local(key)}")
    symbol = p.get("name", key)
    g.add((iri, RDF.type, OWL.NamedIndividual))
    g.add((iri, RDF.type, TVBO.Parameter))
    g.add((iri, SKOS.notation, Literal(symbol)))
    g.add((iri, RDFS.label, Literal(_scoped_label(parent_iri, symbol, "parameter"))))
    if p.get("description"):
        g.add((iri, DCTERMS.description, Literal(p["description"])))
    if p.get("definition"):
        g.add((iri, SKOS.definition, Literal(p["definition"])))
    if "value" in p and p["value"] is not None:
        g.add((iri, SCHEMA.defaultValue, Literal(p["value"])))
    if p.get("unit"):
        g.add((iri, TVBO.unit, Literal(p["unit"])))
    _add_groundings(g, iri, p)
    g.add((parent_iri, TVBO.hasParameter, iri))


def emit_state_variable(g: Graph, parent_iri: URIRef, key: str, sv: dict) -> None:
    iri = URIRef(f"{parent_iri}/state_variables/{safe_local(key)}")
    symbol = sv.get("name", key)
    g.add((iri, RDF.type, OWL.NamedIndividual))
    g.add((iri, RDF.type, TVBO.StateVariable))
    g.add((iri, SKOS.notation, Literal(symbol)))
    g.add((iri, RDFS.label, Literal(_scoped_label(parent_iri, symbol, "state variable"))))
    if sv.get("description"):
        g.add((iri, DCTERMS.description, Literal(sv["description"])))
    if sv.get("definition"):
        g.add((iri, SKOS.definition, Literal(sv["definition"])))
    _add_equation(g, iri, sv)
    _add_groundings(g, iri, sv)
    g.add((parent_iri, TVBO.hasStateVariable, iri))


def emit_derived_variable(g: Graph, parent_iri: URIRef, key: str, dv: dict) -> None:
    iri = URIRef(f"{parent_iri}/derived_variables/{safe_local(key)}")
    symbol = dv.get("name", key)
    g.add((iri, RDF.type, OWL.NamedIndividual))
    g.add((iri, RDF.type, TVBO.DerivedVariable))
    g.add((iri, SKOS.notation, Literal(symbol)))
    g.add((iri, RDFS.label, Literal(_scoped_label(parent_iri, symbol, "derived variable"))))
    if dv.get("description"):
        g.add((iri, DCTERMS.description, Literal(dv["description"])))
    _add_equation(g, iri, dv)
    _add_groundings(g, iri, dv)
    g.add((parent_iri, TVBO.hasDerivedVariable, iri))


def emit_interface(g: Graph, tool_iri: URIRef, name: str, interface: dict) -> None:
    """A tool's public name as an individual of `tvbo_sw:SoftwareInterface`, linked from the tool by `tvbo_sw:interfaces`.

    The IRI is the tool's with the name as its fragment (`tvbo.explore.database.interface_iri`), so it keeps resolving once codegen stops using the name; the label is the name as the package spells it, qualified by the tool as a parameter's is by its model, and the name its `skos:notation`. `realises` links the name to the TVBO class it implements by `tvbo_sw:realises`, the schema's own predicate.
    """
    iri = URIRef(registry.interface_iri(str(tool_iri), name))
    g.add((iri, RDF.type, OWL.NamedIndividual))
    g.add((iri, RDF.type, TVBO_SW.SoftwareInterface))
    g.add((iri, SKOS.notation, Literal(name)))
    g.add((iri, RDFS.label, Literal(_scoped_label(tool_iri, name, "interface"))))
    for kind in interface.get("kind") or []:
        g.add((iri, TVBO_SW.kind, enum_value("SoftwareInterface", "kind", kind)))
    if interface.get("checked_version"):
        g.add((iri, SCHEMA.softwareVersion, Literal(str(interface["checked_version"]))))
    if interface.get("deprecated"):
        g.add((iri, TVBO_SW.deprecated, Literal(True)))
    if interface.get("replaced_by"):
        g.add((iri, TVBO_SW.replaced_by, Literal(str(interface["replaced_by"]))))
    for concept in interface.get("realises") or []:
        g.add((iri, TVBO_SW.realises, _known_curie(concept, iri, "realises")))
    g.add((tool_iri, TVBO_SW.interfaces, iri))


def emit_model(g: Graph, path: pathlib.Path) -> None:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or "name" not in data:
        return
    name = data["name"]
    iri = record_iri("models", path)
    g.add((iri, RDF.type, OWL.NamedIndividual))
    g.add((iri, RDF.type, TVBO.Dynamics))
    g.add((iri, RDFS.label, Literal(name)))
    _add_display_name(g, iri, data, name)
    if data.get("description"):
        g.add((iri, DCTERMS.description, Literal(data["description"])))
    if data.get("model_type"):
        g.add((iri, TVBO.model_type, enum_value("Dynamics", "model_type", data["model_type"])))
    for key, p in (data.get("parameters") or {}).items():
        if isinstance(p, dict):
            emit_parameter(g, iri, key, p)
    for key, sv in (data.get("state_variables") or {}).items():
        if isinstance(sv, dict):
            emit_state_variable(g, iri, key, sv)
    for key, dv in (data.get("derived_variables") or {}).items():
        if isinstance(dv, dict):
            emit_derived_variable(g, iri, key, dv)
    if required := (data.get("requires_coupling") or {}).get("iri"):
        g.add((iri, TVBO.requiresCoupling, URIRef(expand_curie(required))))
    # Cross-link references to study individuals when citekeys match.
    for ref in data.get("references") or []:
        if isinstance(ref, str):
            nk = _resolve_study(_norm_citekey(ref))
            if nk:
                g.add((iri, DCTERMS.references, _study_iri(nk)))


GENERIC_FOLDER_TYPES: dict[str, URIRef] = {
    "coupling_functions": TVBO.Coupling,
    "graph_generators": TVBO.GraphGenerator,
    "integrators": TVBO.Integrator,
    "networks": TVBO.Network,
    "software": TVBO_SW.SimulationTool,
    "experiments": TVBO.SimulationExperiment,
    "continuations": TVBO.Continuation,
    "functions": TVBO.Function,
    "themes": TVBO.Theme,
    "observation_models": TVBO.Observation,
    "atlases": ATOM.BrainAtlas,
    "coordinate_spaces": ATOM.CommonCoordinateSpace,
    "studies": SCHEMA.ScholarlyArticle,
}
"""Database folder name -> class IRI, covering every non-model category handled by `emit_generic_record`.

`studies/` holds one yaml per study, generated from the bibtex bibliographies by `scripts/ontology/bib_to_studies.py`; those records are typed against schema.org rather than a new tvbo class, and their specific subtypes (Book / Thesis / etc.) are refined per record from `STUDY_TYPE_MAP`. `atlases/` and `coordinate_spaces/` take the SANDS classes from `ATOM`.
"""


# bibtex/study `type:` -> schema.org subclass for individual typing.
STUDY_TYPE_MAP: dict[str, URIRef] = {
    "article": SCHEMA.ScholarlyArticle,
    "conference_paper": SCHEMA.ScholarlyArticle,
    "book": SCHEMA.Book,
    "book_chapter": SCHEMA.Chapter,
    "thesis": SCHEMA.Thesis,
    "technical_report": SCHEMA.Report,
    "preprint": SCHEMA.ScholarlyArticle,
    "misc": SCHEMA.CreativeWork,
}


def _add_display_name(g: Graph, iri: URIRef, data: dict, label: str) -> None:
    """State a record's YAML `label:`, the name a reader is shown, as its `skos:prefLabel` where it differs from its `rdfs:label`, the record's name."""
    if data.get("label") and str(data["label"]) != label:
        g.add((iri, SKOS.prefLabel, Literal(str(data["label"]))))


def _distinguish_shared_labels(g: Graph) -> None:
    """Add its class to the label of every individual that shares its label with another or with a term of the schema: `Linear (coupling)` beside `Linear (dynamical system)`, as two records of one name in different collections are, and `default (theme)` beside the slot `default`. The class is worded as the schema ontology labels it, by its title where it has one.

    Raises:
        SystemExit: A subject of a shared label without exactly one class, or two subjects that still share a label once their classes are added, such as two parameters of one name under records of one name in different collections.
    """
    holders = defaultdict(list)
    for subject, label in g.subject_objects(RDFS.label):
        holders[label].append(subject)
    taken = schema_labels()
    view = owl_generator().schemaview
    qualified = set()
    for label, subjects in holders.items():
        if len(subjects) == 1 and str(label) not in taken:
            continue
        for subject in subjects:
            classes = set(g.objects(subject, RDF.type)) - {OWL.NamedIndividual}
            if len(classes) != 1:
                raise SystemExit(
                    f"{subject} shares the label {str(label)!r} and has {len(classes)} classes, not one to tell it apart by."
                )
            cls = classes.pop()
            local = re.split("[/#]", cls)[-1]
            schema_class = view.get_class(local) if cls.startswith(TVBO) else None
            renamed = Literal(f"{label} ({phrase(schema_class and schema_class.title or local)})")
            g.remove((subject, RDFS.label, label))
            g.add((subject, RDFS.label, renamed))
            qualified.add(renamed)
    counts = Counter(g.objects(None, RDFS.label))
    clashes = sorted(str(label) for label in qualified if counts[label] > 1)
    if clashes:
        raise SystemExit(f"Individuals of the A-box share the labels {clashes}, which their classes do not tell apart.")


_FILENAME_LABEL_FOLDERS = {"atlases", "networks", "coordinate_spaces"}
"""Folders whose YAML `name:` field is a generic family identifier (all Schaefer2018 atlases share `name: Schaefer2018`). Their records take the BIDS-style filename stem as the unique `rdfs:label` and keep `name:` as a `skos:altLabel`, which avoids ROBOT `duplicate_label` ERRORs."""


def emit_generic_record(g: Graph, folder: str, cls_iri: URIRef, path: pathlib.Path) -> URIRef | None:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        return None
    if folder == "studies":
        # references.bib is the source of truth: resolve the full bibliographic record by citekey (= filename stem) and let it back-fill the slim study pointer. YAML-authored keys (e.g. doi) win on overlap.
        bib = _STUDY_BIB.get(path.stem)
        if bib:
            data = {**bib, **data}
    name = str(data.get("name") or path.stem)
    label = path.stem if folder in _FILENAME_LABEL_FOLDERS else name
    iri = record_iri(folder, path)
    g.add((iri, RDF.type, OWL.NamedIndividual))
    # Studies refine their schema.org subtype based on the bibtex entry type.
    if folder == "studies":
        cls_iri = STUDY_TYPE_MAP.get(str(data.get("type") or ""), cls_iri)
    g.add((iri, RDF.type, cls_iri))
    g.add((iri, RDFS.label, Literal(label)))
    if name != label:
        g.add((iri, SKOS.altLabel, Literal(name)))
    _add_display_name(g, iri, data, label)
    if data.get("description"):
        g.add((iri, DCTERMS.description, Literal(str(data["description"]))))
    # Common scalar metadata on software / experiments / coord-spaces / studies.
    for slot, prop in (
        ("homepage", SCHEMA.url),
        ("url", SCHEMA.url),
        ("repository", SCHEMA.codeRepository),
        ("doi", SCHEMA.identifier),
        ("license", DCTERMS.license),
        ("abbreviation", SKOS.altLabel),
        ("nativeUnit", TVBO.unit),
        ("anatomicalAxesOrientation", ATOM.anatomicalAxesOrientation),
        ("axesOrigin", ATOM.axesOrigin),
        ("title", DCTERMS.title),
        ("year", DCTERMS.issued),
        ("journal", SCHEMA.isPartOf),
        ("booktitle", SCHEMA.isPartOf),
        ("publisher", SCHEMA.publisher),
        ("volume", SCHEMA.volumeNumber),
        ("number", SCHEMA.issueNumber),
        ("pages", SCHEMA.pagination),
    ):
        if data.get(slot):
            g.add((iri, prop, Literal(str(data[slot]))))
    for alt in data.get("alternateName") or []:
        g.add((iri, SKOS.altLabel, Literal(str(alt))))
    for author in data.get("authors") or []:
        g.add((iri, SCHEMA.author, Literal(str(author))))
    _add_groundings(g, iri, data)
    # Cross-link: any string in `references:` that matches a study citekey becomes a `dcterms:references` link to the corresponding study IRI.
    for ref in data.get("references") or []:
        if isinstance(ref, str):
            nk = _resolve_study(_norm_citekey(ref))
            if nk:
                g.add((iri, DCTERMS.references, _study_iri(nk)))
    rp = data.get("reference_publication")
    if isinstance(rp, str):
        nk = _resolve_study(_norm_citekey(rp))
        if nk:
            g.add((iri, DCTERMS.references, _study_iri(nk)))
    # Reuse the model emitters for nested parameters / state_variables / derived_variables so coverage is identical across categories.
    for key, p in (data.get("parameters") or {}).items():
        if isinstance(p, dict):
            emit_parameter(g, iri, key, p)
    for key, sv in (data.get("state_variables") or {}).items():
        if isinstance(sv, dict):
            emit_state_variable(g, iri, key, sv)
    for key, dv in (data.get("derived_variables") or {}).items():
        if isinstance(dv, dict):
            emit_derived_variable(g, iri, key, dv)
    for name, interface in (data.get("interfaces") or {}).items():
        if isinstance(interface, dict):
            emit_interface(g, iri, name, interface)
    return iri


def build_graph() -> Graph:
    g = Graph()
    g.bind("owl", OWL)
    for pfx, base in schema_namespaces().items():
        g.bind(pfx, base)

    onto = URIRef("https://w3id.org/tvbo/abox")
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, DCTERMS.title, Literal("TVB-O A-box (database individuals)")))
    g.add(
        (
            onto,
            DCTERMS.description,
            Literal(
                "Generated A-box: one owl:NamedIndividual per YAML database entry. "
                "Companion to ontology/tvb-o-struct.owl (T-box) and "
                "ontology/tvb-o-axioms.ttl (axioms). Replaces the legacy "
                "tvbo/explore/ontology/data/tvb-o.owl A-box."
            ),
        )
    )
    g.add((onto, DCTERMS.license, URIRef("https://creativecommons.org/licenses/by/4.0/")))
    g.add((onto, RDFS.seeAlso, URIRef("https://w3id.org/tvbo/struct")))
    g.add((onto, RDFS.seeAlso, URIRef("https://w3id.org/tvbo/axioms")))
    # Pre-scan studies/ so emitters can resolve `references:` strings to study individual IRIs before emission. Order-independent.
    _STUDY_CITEKEYS.clear()
    _STUDY_CITEKEYS_CI.clear()
    for sp in (DB / "studies").glob("*.yaml"):
        _STUDY_CITEKEYS.add(sp.stem)
        _STUDY_CITEKEYS_CI[sp.stem.lower()] = sp.stem
    _STUDY_BIB.clear()
    _STUDY_BIB.update(load_bib_records())

    for path in sorted((DB / "models").rglob("*.yaml")):
        emit_model(g, path)
    for folder, cls_iri in GENERIC_FOLDER_TYPES.items():
        for path in sorted((DB / folder).rglob("*.yaml")):
            emit_generic_record(g, folder, cls_iri, path)
    _distinguish_shared_labels(g)
    return g


def main() -> int:
    """Build the A-box, move the grounding triples into the companion bio graph and serialize both files.

    `make gen-merged` merges the two back into `tvbo.owl`.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", default=str(ROOT / "ontology" / "tvb-o-data.ttl"))
    ap.add_argument(
        "--bio-output",
        default=str(ROOT / "ontology" / "tvb-o-biology.ttl"),
        help=(
            "Grounding links (tvbo:surrogate_of to GO, UBERON, LOINC, SNOMED CT and the like) are split out of the structural A-box into this companion file."
        ),
    )
    args = ap.parse_args()

    g = build_graph()

    bio = Graph()
    for pfx, ns in g.namespaces():
        bio.bind(pfx, ns)
    for pred in (TVBO.surrogate_of, OBOINOWL.hasDbXref):
        for triple in list(g.triples((None, pred, None))):
            g.remove(triple)
            bio.add(triple)

    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(destination=str(out), format="turtle")
    bio_out = pathlib.Path(args.bio_output)
    bio_out.parent.mkdir(parents=True, exist_ok=True)
    bio.serialize(destination=str(bio_out), format="turtle")
    n_inds = sum(1 for _ in g.subjects(RDF.type, OWL.NamedIndividual))
    n_models = sum(1 for _ in g.subjects(RDF.type, TVBO.Dynamics))
    n_params = sum(1 for _ in g.subjects(RDF.type, TVBO.Parameter))
    n_svs = sum(1 for _ in g.subjects(RDF.type, TVBO.StateVariable))
    print(f"Wrote {out}")
    print(f"  triples:           {len(g)}")
    print(f"  NamedIndividuals:  {n_inds}")
    print(f"  Dynamics models:   {n_models}")
    print(f"  Parameters:        {n_params}")
    print(f"  StateVariables:    {n_svs}")
    n_dv = sum(1 for _ in g.subjects(RDF.type, TVBO.DerivedVariable))
    print(f"  DerivedVariables:  {n_dv}")
    for folder, cls_iri in GENERIC_FOLDER_TYPES.items():
        n = sum(1 for _ in g.subjects(RDF.type, cls_iri))
        local = str(cls_iri).rsplit("/", 1)[-1]
        print(f"  {local + ' (' + folder + ')':<36}{n}")
    print(f"Wrote {bio_out}")
    print(f"  grounding links (surrogate_of):     {len(bio)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
