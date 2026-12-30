"""Loads the merged ontology when it is first asked for."""

import functools
import tempfile

import owlready2
from owlready2 import get_ontology

from tvbo.explore.ontology import ONTO_DIR

ONTOLOGY_FILENAME = "tvb-o.owl"


def loaded_ontology_path() -> str:
    """Absolute path of the ontology artifact this module parses."""
    return str(ONTO_DIR / ONTOLOGY_FILENAME)


def _assert_class_based(loaded_ontology) -> None:
    """Fail loudly when the parsed artifact cannot serve this module's class-based API.

    Every helper here — `search_class`, `.descendants()`, `get_property_annotation` — reads OWL classes and class axioms. The generated artifact `tvbo.owl` expresses the same knowledge as named individuals instead, so pointing this loader at it makes those helpers return empty results rather than raise, which surfaces downstream as a plausible but wrong answer. This check turns that silent mode into an error naming the file.
    """

    def _obo_count(entities) -> int:
        return sum(1 for e in entities if "obolibrary.org/obo/" in (getattr(e, "iri", "") or ""))

    if not _obo_count(loaded_ontology.classes()) and _obo_count(loaded_ontology.individuals()):
        raise RuntimeError(
            f"{loaded_ontology_path()} carries its external ontology terms as named individuals, not OWL classes, "
            "so the class-based API here returns empty results instead of raising. Query the generated ontology's "
            "individuals and `tvbo:surrogate_of` triples directly, or load the class-based artifact."
        )


@functools.cache
def load_ontology():
    """Parse the TVB-O ontology once and return it (memoised for the process).

    The parse is deferred to first real use, behind the lazy proxy below. The ontology is metadata only — consulted to fill in a missing specification or build a model, never needed to generate or run code — but parsing it at import made every `import tvbo` load the `.owl` file through the class modules that import this one. That is expensive, and it collided with JAX's GC callback badly enough to crash the kernel.

    The public surface is unchanged: `onto` still behaves like the loaded ontology for attribute access, item access, iteration and `with onto:`, `get_onto()` returns it, and `iri` and `namespace` stay importable module attributes, resolved lazily through PEP 562.
    """
    with open(loaded_ontology_path(), encoding="utf-8") as f:
        xml = f.read()
    # Drop the remote NIF-Ontology import so the load stays offline.
    xml = xml.replace(
        '<owl:imports rdf:resource="https://raw.githubusercontent.com/SciCrunch/NIF-Ontology/atlas/ttl/atom.ttl"/>',
        "",
    )
    with tempfile.NamedTemporaryFile(suffix=".owl", delete=False, mode="w", encoding="utf-8") as tmp:
        tmp.write(xml)
        tmp_path = tmp.name
    loaded_ontology = get_ontology("file://" + tmp_path).load()
    loaded_ontology.load()  # TODO: check if the redundant reload can be removed
    _assert_class_based(loaded_ontology)
    return loaded_ontology


class _LazyOntologyProxy:
    """Stand-in for the TVB-O ontology that loads it on first use.

    Keeps the ``onto`` API intact — attribute access (``onto.JansenRit``), item access (``onto[iri]``), iteration and ``with onto:`` all forward to the real ontology and trigger the parse only when first touched.
    """

    __slots__ = ()

    def __getattr__(self, name):
        return getattr(load_ontology(), name)

    def __getitem__(self, key):
        return load_ontology()[key]

    def __iter__(self):
        return iter(load_ontology())

    def __enter__(self):
        return load_ontology().__enter__()

    def __exit__(self, *exc):
        return load_ontology().__exit__(*exc)

    def __repr__(self):
        is_loaded = load_ontology.cache_info().currsize > 0
        return f"<TVB-O ontology (lazy proxy; loaded={is_loaded})>"


onto = _LazyOntologyProxy()


def get_onto() -> owlready2.namespace.Ontology:
    """Return the loaded TVB-O ontology object.

    Returns:
        The loaded `owlready2` ontology backing this module.
    """
    return load_ontology()
