"""The IRIs and the words the schema ontology gives the schema's terms, shared by the ontology generators.

LinkML's `gen-owl` is the one authority on the IRIs: `gen_abox.py` names an enum value in the A-box, and `gen_units.py` states a unit's QUDT facts, by the IRI the T-box declares for that value. `term_label` writes a schema name in the words its label shows it in.
"""

from __future__ import annotations

import functools
import pathlib
import re

from linkml.generators.owlgen import OwlSchemaGenerator
from rdflib import URIRef

SCHEMA = pathlib.Path(__file__).resolve().parents[2] / "schema" / "tvbo_datamodel.yaml"


@functools.cache
def owl_generator() -> OwlSchemaGenerator:
    """LinkML's OWL generator on the schema, which `make gen-owl` runs."""
    return OwlSchemaGenerator(str(SCHEMA))


def enum_member(enum: str, value: str) -> URIRef:
    """The IRI the schema ontology declares for *value* of *enum*: the value's `meaning` where the schema gives one, the enum's IRI with the value as fragment otherwise.

    Raises:
        ValueError: *value* is not a permissible value of *enum*.
    """
    generator = owl_generator()
    return URIRef(generator._permissible_value_uri(str(value), generator._enum_uri(enum), generator.schemaview.get_enum(enum)))


def words(name: str) -> list[str]:
    """The words of a schema name: its `_`-separated parts, each split where a capital starts a word, a run of capitals kept as one acronym (`PDESolver`: `PDE`, `Solver`), and a trailing `Enum` dropped."""
    found = [word for part in name.split("_") for word in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+", part)]
    return found[:-1] if len(found) > 1 and found[-1] == "Enum" else found


def phrase(name: str) -> str:
    """*name* in lower-case words, an acronym kept in capitals: `model_type` is `model type`, `DBSProtocol` is `DBS protocol`."""
    return " ".join(word if word.isupper() else word.lower() for word in words(name))


def sentence(name: str) -> str:
    """*name* as a class is labelled: its `phrase` with the first letter capitalised, `SimulationExperiment` as `Simulation experiment`."""
    text = phrase(name)
    return text[:1].upper() + text[1:]


def term_label(name: str, title: str | None = None, *, prop: bool = False) -> str:
    """The label of a schema class, enum or slot before two of one label are told apart: a slot in lower-case words (`model type`), a class or an enum as a sentence, by its title where it has one (`Dynamical system` for `Dynamics`)."""
    return (phrase if prop else sentence)(title or name)


def schema_labels() -> set[str]:
    """The labels the schema ontology gives the schema's classes, enums and slots before it tells apart two of one label, which a record of the A-box may not take as its own."""
    view = owl_generator().schemaview
    classes = {term_label(name, cls.title) for name, cls in view.all_classes().items()}
    return (
        classes | {term_label(name) for name in view.all_enums()} | {term_label(name, prop=True) for name in view.all_slots()}
    )
