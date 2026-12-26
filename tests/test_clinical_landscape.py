"""The clinical layer of the shipped ontology counted as a study analysis: the arrays agree with each other and with the totals."""

from pathlib import Path

import pytest
import rdflib

from tvbo.explore.database import curated_key, database_dir, resolve_iri
from tvbo.explore.ontology.clinical import CLINICAL, clinical_landscape
from tvbo.explore.ontology.grounding import load_world
from tvbo.explore.ontology.query import sparql_query


@pytest.fixture(scope="module")
def landscape():
    return clinical_landscape()


def test_shapes_and_totals_agree(landscape):
    apps = landscape["applications"]
    assert apps.dims == ("domain", "model")
    assert apps.sizes == {"domain": landscape["n_domains"], "model": landscape["n_models"]}
    assert int(landscape["studies_by_domain"].sum()) >= landscape["n_studies"] > 0


def test_every_domain_and_model_is_used(landscape):
    apps = landscape["applications"]
    assert (apps.sum("model") > 0).all()
    assert (apps.sum("domain") > 0).all()


def test_domains_are_grouped_by_icd11_chapter(landscape):
    chapters = list(landscape["studies_by_domain"].coords["chapter"].values)
    assert chapters == sorted(chapters)
    assert all(code for code in landscape["studies_by_domain"].coords["icd11"].values)


def test_every_model_a_study_used_is_a_curated_record():
    """Every model a clinical application study uses is a record of the curated model database, so each study reaches a runnable model."""
    world = load_world()
    used = {
        m.iri
        for (m,) in sparql_query(
            f"SELECT DISTINCT ?m WHERE {{ ?s <{CLINICAL}usesNodeDynamics> ?m . }}", flatten_result=False, world=world
        )
    }
    assert used
    assert {m for m in used if curated_key(m, "Dynamics") is None} == set()
    assert all(resolve_iri(m).is_file() for m in used)


def _clinical_sources() -> rdflib.Graph:
    return rdflib.Graph().parse(Path(__file__).parent.parent / "ontology" / "tvb-o-clinical.ttl")


def test_a_clinical_study_with_a_curated_record_is_described_on_the_record():
    """A study `tvbo/explore/database/studies/` holds a record of is described at that record's IRI, not at a second one in the clinical namespace."""
    curated = {path.stem for path in database_dir("Study").glob("*.yaml")}
    studies = _clinical_sources().subjects(rdflib.RDF.type, rdflib.URIRef(f"{CLINICAL}ClinicalApplicationStudy"))

    assert {str(s) for s in studies if str(s).removeprefix(f"{CLINICAL}study-") in curated} == set()


def test_the_clinical_sources_describe_only_clinical_subjects():
    """`make gen-runtime-onto` replaces the clinical layer of `tvb-o.owl` by deleting every triple whose subject is in the clinical namespace or a clinical application study before it merges the sources again (`ontology/clinical-premerge.ru`), so a triple the sources assert about any other subject would pile up on every rebuild."""
    graph = _clinical_sources()
    studies = set(graph.subjects(rdflib.RDF.type, rdflib.URIRef(f"{CLINICAL}ClinicalApplicationStudy")))
    foreign = {str(s) for s in graph.subjects() if not str(s).startswith(CLINICAL) and s not in studies}
    assert not foreign, (
        f"{sorted(foreign)} are described in the clinical sources but are neither clinical terms nor clinical studies"
    )
