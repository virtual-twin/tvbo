"""The backends TVBO runs or emits through are declared on the curated tool records, and the declaration is complete.

A backend is one entry of a `SimulationTool` record's `backends`: its key and aliases, the tasks it performs, the capabilities it provides and the sweep axes it batches. The export registry, the run dispatch, the workflow planner and the refusal of an experiment a backend cannot honour all read these entries, so each name has to resolve to one of them and the vocabulary has to hold every term the ontology states.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from rdflib import Graph, Namespace
from rdflib.namespace import RDF, RDFS

from tvbo.generate import formats as registry
from tvbo.specify.datamodel import Backend, SimulationTool

pytestmark = pytest.mark.backend_core

TVBO = Namespace("https://w3id.org/tvbo/")
AXIOMS = Path(__file__).resolve().parent.parent / "ontology" / "tvb-o-axioms.ttl"


def _individuals(of_class: str) -> set[str]:
    return set(re.findall(rf"^tvbo:(\w+)\s+a tvbo:{of_class} ;", AXIOMS.read_text(encoding="utf-8"), re.MULTILINE))


def _enum(name: str) -> set[str]:
    from tvbo.specify import datamodel

    return {member.value for member in getattr(datamodel, name)}


@pytest.mark.parametrize(
    ("enum", "ontology_class"), [("BackendCapability", "BackendCapability"), ("SimulationTask", "SimulationTask")]
)
def test_the_vocabulary_holds_every_individual_the_ontology_states(enum: str, ontology_class: str):
    stated = _individuals(ontology_class)
    assert stated, f"no tvbo:{ontology_class} individual was read from {AXIOMS.name}"
    assert stated <= _enum(enum)


def _ontology_backends() -> dict[str, dict[str, set[str]]]:
    """Each `tvbo:Backend` individual of the axioms by its label, with the tasks, capabilities and integration methods it is stated to have."""
    axioms = Graph().parse(AXIOMS, format="turtle")
    relations = {"performs": "supportsTask", "supports": "providesCapability", "integrates_by": "integratesBy"}
    return {
        str(axioms.value(backend, RDFS.label)): {
            slot: {str(value).rsplit("/", 1)[1] for value in axioms.objects(backend, TVBO[relation])}
            for slot, relation in relations.items()
        }
        for backend in axioms.subjects(RDF.type, TVBO.Backend)
    }


def test_a_record_states_what_the_ontology_states_of_its_backend():
    """The ontology's backend individuals restate the records, so each has to agree with the record of the same label on the tasks, the methods and the engine capabilities, which are the ones the ontology names."""
    engine = _individuals("BackendCapability")
    by_label = {backend.label: backend for backend in Backend.every()}
    stated = _ontology_backends()
    assert len(stated) >= 9
    for label, claims in stated.items():
        backend = by_label[label]
        assert set(backend.performs) == claims["performs"], label
        assert set(backend.supports) & engine == claims["supports"], label
        assert set(backend.integrates_by) == claims["integrates_by"], label


def test_a_backend_is_selected_by_its_key_or_an_alias():
    assert Backend.of("networkdynamics") is Backend.of("nd") is Backend.of("NetworkDynamics.jl")
    assert Backend.of("numpy").key == "python"
    assert Backend.find("yaml") is None
    with pytest.raises(ValueError, match="Unknown backend 'nope'. Known: .*tvboptim"):
        Backend.of("nope")


def test_every_backend_is_listed_once_tool_by_tool():
    """Each backend once, the tools in the order of their names and a tool's backends in the order its record declares them, so the backends one tool hosts sit together."""
    keys = [backend.key for backend in Backend.every()]
    assert len(keys) == len(set(keys))
    assert {"jax", "tvboptim", "tvb", "python", "pyrates", "networkdynamics", "julia", "modelingtoolkit"} <= set(keys)
    tools = [SimulationTool.for_format(key).name for key in keys]
    assert tools == sorted(tools, key=str.casefold)
    assert keys[tools.index("TVB") :][:4] == ["tvb", "rateml", "rateml-cuda", "rateml-driver"]


def test_a_backend_names_the_tool_that_declares_it():
    assert SimulationTool.for_format("tvboptim").name == "TVB-Optim"
    assert SimulationTool.for_format("cuda").name == "TVB"


def test_a_backend_takes_every_name_its_export_format_takes():
    """A format that is a backend is reached by the same names through `tvbo export --format` and `tvbo run --backend`."""
    for fmt in registry.list_formats():
        backend = Backend.find(fmt.key)
        if backend is not None:
            assert {alias.lower() for alias in fmt.aliases} <= set(backend.aliases), fmt.key


def test_a_backend_states_the_axes_it_batches():
    assert Backend.of("tvboptim").can_vectorize("noise_seed")
    assert not Backend.of("tvb").can_vectorize("parameters")
