# Copyright © 2023 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""--- title: "Ontology Module for TVB-O" author: Leon Martin.

This module provides a set of functions to interact with the ontology of TVB-O.
It includes functions to:

- Retrieve package version.
- Render ontology objects using labels or IRIs.
- Access and extract various parts of the ontology like models, variables, parameters, etc.
- Compare different models based on their parameters.
- Get properties of parameters.

### Usage:
```python
from tvbo.explore.ontology import owl as ontology
from tvbo.explore.ontology.model_parts import get_model
jansen_rit_model = get_model("JansenRit")
```

Author:
    Leon K. Martin (2023)

Copyright:
    Copyright (c) 2023 Charité Universitätsmedizin Berlin
"""

import ast
import re

import numpy as np
import owlready2
from owlready2 import default_world, set_render_func

from tvbo.explore.ontology import query as _query_mod
from tvbo.explore.ontology.loading import load_ontology, loaded_ontology_path, onto

# %%

np.random.seed(1312)


def __getattr__(name):  # PEP 562: resolve ontology-derived module attributes on demand.
    if name == "iri":
        return load_ontology().base_iri
    if name == "namespace":
        loaded_ontology = load_ontology()
        return loaded_ontology.get_namespace(loaded_ontology.base_iri)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# %% global functions


def render_using_label(entity) -> str:
    """Renders the ontology objects using their labels.

    Parameters:
        entity (owlready2.entity): The ontology class or entity to be rendered.

    Returns:
        str: The label of the given ontology entity.
    """
    return entity.label.first() or entity.name


# Needed later for Parameter specification
def intersection(lst1, lst2) -> list:
    """Computes the intersection of two lists.

    Parameters:
        lst1 (list): The first list.
        lst2 (list): The second list.

    Returns:
        list: The intersection of the two given lists.
    """
    lst1 = list(lst1)
    lst2 = list(lst2)
    lst3 = [value for value in lst1 if value in lst2]
    return lst3


# %% OWL Miscellaneous

set_render_func(render_using_label)


# %% Functions for extracting TVB-O variables. An NMM name must match the model's label in TVBO.
def wrap_text(text, line_length=100, line_breaks="\n") -> str:
    """Pretty print a string with automatic line breaks at specified intervals, while preserving existing new lines.

    Parameters:
        text (str): The text to be printed.
        line_length (int): The maximum length of each line.
    """

    def wrap_line(line):
        """Wrap a single line to `line_length`, inserting `line_breaks` between words."""
        words = line.split()
        wrapped_line = ""
        current_length = 0

        for word in words:
            if current_length + len(word) + 1 <= line_length:
                wrapped_line += word + " "
                current_length += len(word) + 1
            else:
                wrapped_line += line_breaks + word + " "
                current_length = len(word) + 1

        return wrapped_line

    # Split the text into lines and apply wrapping to each line
    lines = text.split("\n")
    wrapped_text = line_breaks.join(wrap_line(line) for line in lines)

    return wrapped_text


def hangident(text, indent=4) -> str:
    """Indent a string by a specified amount.

    Parameters:
        text (str): The text to be indented.
        indent (int): The amount to indent the text by.
    """
    splitted = text.split("\n")
    return splitted[0] + "\n" + "\n".join(" " * indent + line for line in splitted[1:])


_CLASS_INDEX = None
"""``(by IRI fragment, by label)``, built on the first miss. Traversing every class forces
the metadata-only ontology to load, so it is done once rather than per lookup."""


def resolve_class(name: str):
    """The ontology class *name* refers to, by IRI fragment or by label.

    ``onto[...]`` resolves a fragment only within the ontology's own IRI, so every class reached through an import — ``Annotation``, ``Space``, the UBERON and NCBITaxon terms — is invisible to it. The imported classes are searched here too.

    Both lookups are exact. The ontology's own ``label_search`` matches loosely, which is right for a search box and wrong for resolving a name: it answers ``'Annotation'`` with ``'annotation criteria application'``, a different class, with no sign that it guessed. A name that matches nothing raises rather than yielding ``None`` for the caller to fail on later.

    Raises:
        KeyError: If no class carries that IRI fragment or that exact label.
    """
    found = onto[name]
    if found is not None:
        return found

    global _CLASS_INDEX
    if _CLASS_INDEX is None:
        by_label, by_fragment = {}, {}
        for cls in onto.classes():
            by_fragment.setdefault(cls.name, cls)
            label = cls.label.first()
            if label:
                by_label.setdefault(label, cls)
        _CLASS_INDEX = (by_fragment, by_label)

    by_fragment, by_label = _CLASS_INDEX
    found = by_fragment.get(name) or by_label.get(name)
    if found is None:
        raise KeyError(f"no ontology class with the IRI fragment or label {name!r}")
    return found


def get_info(cls) -> str:
    """Build a formatted text summary of an ontology class with its definition and references.

    A class states as much of itself as it carries. 776 of the ontology's 1516 classes have no ``definition`` and 13 have no ``label``; reading either unconditionally is what made this raise ``AttributeError`` on more than half of them. The IRI fragment stands in for a missing label, and a missing definition simply leaves that section out. ``definition`` and ``has_reference`` are annotation properties TVB-O declares, so a class from an imported ontology — ``owl:Thing`` among them — does not carry the properties at all, let alone empty ones.

    Args:
        cls: The ontology class, or a string naming it by IRI fragment or by label.

    Returns:
        A multi-line string with the class label as a heading, its wrapped definition when it has one, and a references section when it has references.

    Raises:
        KeyError: If a string names no class in the ontology.
    """
    from tvbo.explore.bibliography import render_citation

    if isinstance(cls, str):
        cls = resolve_class(cls)

    heading = cls.label.first() or cls.name
    info = heading + "\n" + "=" * len(heading) + "\n\n"

    definition = getattr(cls, "definition", None)
    definition = definition.first() if definition else None
    if definition:
        info += wrap_text(definition)

    references = getattr(cls, "has_reference", None) or []
    if len(references) > 0:
        info += "\n\n"
        info += "References\n"
        info += "-" * 10 + "\n"
        for ref in references:
            info += hangident(wrap_text(render_citation(ref))) + "\n"
    return info


def search_class(
    label,
) -> owlready2.ThingClass | owlready2.triplelite._SearchList:
    """Searches for an ontology class using a given label.

    Parameters:
        label (str): The label to search for, with regex support.

    Returns:
        owlready2.ThingClass or owlready2.triplelite._SearchList:
        The ontology class(es) that match the given label.
    """
    tvbo_classes = onto.search(label=label)
    if not len(tvbo_classes):
        raise LookupError(f"No ontology entity is labelled {label!r} in {loaded_ontology_path()}.")
    if len(tvbo_classes) == 1:
        tvbo_classes = tvbo_classes.first()
    return tvbo_classes


def get_type(c: owlready2.ThingClass) -> owlready2.ThingClass:
    """Retrieves the type of a TVB class for a given entity.

    Parameters:
        c: The TVB class instance.

    Returns:
        str: The type of the TVB entity.
    """
    try:
        ancestors = c.ancestors()
    except AttributeError:
        ancestors = c.is_a

    types = [
        onto.Coupling,
        onto.NeuralMassModel,
        onto.IntegrationMethod,
        onto.Noise,
        onto.TVBGO,
        onto.JournalArticle,
    ]

    for entity_type in types:
        if entity_type in ancestors:
            return entity_type

    return onto.TheVirtualBrain


def get_def(cls, mode="short") -> str:
    """Retrieve the description or definition of a class based on the specified mode.

    This function fetches either a short description or a long definition of the given class.
    If the requested type (short or long) is not available, it attempts to fetch the other type.

    Parameters
    ----------
    cls : class
        The class for which the description or definition is being retrieved.
    mode : str, optional
        The mode specifying the type of text to retrieve: 'short' for a brief description or 'long' for a detailed definition. The default is 'short'.

    Returns:
    -------
    str
        The description or definition of the class. If neither is available, it returns None.

    """
    desc = cls.description.first() if cls.description else ""
    defi = cls.definition.first() if cls.definition else ""

    if mode == "short" and desc != "":
        return desc
    elif mode == "short" and desc == "" and defi != "":
        return defi.split(".")[0]
    elif mode == "long" and defi != "":
        return defi
    else:
        return ""


def get_integrator(integration_method="Heun") -> owlready2.ThingClass:
    """Retrieve the ontology class for a named integration method.

    Args:
        integration_method: The label of the integration method to look up.

    Returns:
        The matching integration-method class, or `None` if none is found. When several match, the first is returned (with a message printed).
    """
    search_res = _query_mod.label_search(integration_method)

    available_integrators = onto.IntegrationMethod.descendants(include_self=False)

    av_int = intersection(search_res, available_integrators)

    if len(av_int) == 0:
        return None
    if len(av_int) > 1:
        print("Multiple integrators found for method: ", integration_method)
        print("Available integrators: ", av_int)
        print("Using the first one: ", av_int[0])
    return av_int[0]


def get_coupling_functions() -> dict[str, owlready2.ThingClass]:
    """Return all coupling-function classes keyed by their label.

    Returns:
        A dictionary mapping each coupling function's label to its ontology class.
    """
    return {CF.label.first(): CF for CF in onto.Coupling.subclasses()}


def get_coupling_function(label="Linear", verbose=True) -> owlready2.ThingClass | None:
    """Retrieve a coupling-function class by its label or a synonym.

    Args:
        label: The label (or synonym) of the coupling function to retrieve.
        verbose: If True, print the valid coupling functions when the label is not found.

    Returns:
        The matching coupling-function class, or `None` if it is not found.
    """
    coupling_functions = get_coupling_functions()
    synonyms = dict()
    for cf in coupling_functions.values():
        synonyms.update({s: cf for s in cf.synonym})
    if label in coupling_functions.keys():
        CF = coupling_functions[label]
    elif label in synonyms.keys():
        CF = synonyms[label]
    else:
        if verbose:
            print(f"Coupling function {label} not found.\nValid coupling functions are: {coupling_functions.keys()}")
        return None
    default_world.full_text_search_properties.append(CF)
    return CF


def get_property_annotation(tvbo_class, property) -> list[owlready2.ThingClass]:
    """Retrieves annotations for a given ontology class and property.

    Parameters:
        tvbo_class (owlready2.ThingClass or str): The ontology class to retrieve annotations for.
        property (str): The property to retrieve annotations for.

    Returns:
        list: The annotations for the given ontology class and property.
    """
    if not isinstance(tvbo_class, list):
        tvbo_class = [tvbo_class]

    CE = list(
        default_world.sparql(
            """
                PREFIX tvb-o: <https://w3id.org/tvbo/>
                SELECT  ?x    WHERE {

                    ?class owl:someValuesFrom ??
                    ?class owl:onProperty """
            + property
            + """
                    ?x rdfs:subClassOf* ?class
        }
            """,
            tvbo_class,
        )
    )
    return CE


# Class Properties #
def get_object_properties(ontology_class, include_restriction=True):
    """Collect the object-property relationships of an ontology class.

    Args:
        ontology_class: The ontology class to inspect.
        include_restriction: If True, include `owl:someValuesFrom`-style restriction relationships.

    Returns:
        A list of single-key dictionaries mapping each property name (or
        `"is_a"`) to its target value.
    """
    object_properties = []
    for _p, o in _query_mod.get_class_relationships(ontology_class):
        if isinstance(o, owlready2.class_construct.Restriction):
            if include_restriction:
                if {o.property.name: o.value} not in object_properties:
                    object_properties.append({o.property.name: o.value})

        elif isinstance(o, owlready2.ThingClass):
            if {"is_a": o} not in object_properties:
                object_properties.append({"is_a": o})

    return object_properties


def get_class_properties(cls):
    """Collect the label, identifier, annotation, and object properties of a class.

    Args:
        cls: The ontology class, or its label string to look up in the ontology.

    Returns:
        A dictionary with the class's `label`, `identifier`,
        `annotation_properties`, and `object_properties`.
    """
    if isinstance(cls, str):
        cls = resolve_class(cls)

    prop = dict()
    prop["label"] = cls.label.first()
    prop["identifier"] = cls.identifier.first() if hasattr(cls, "identifier") else None
    prop["annotation_properties"] = {}

    for annot_prop in onto.annotation_properties():
        val = getattr(cls, annot_prop.python_name, [])
        if len(val) > 0:
            val = val[0]
            if annot_prop.python_name in ["value", "defaultValue"]:
                try:
                    val = ast.literal_eval(val)
                except Exception:
                    pass
            prop["annotation_properties"][annot_prop.python_name] = val

    prop["object_properties"] = get_object_properties(cls)
    return prop


def get_all_annotations(prop) -> list[str]:
    """Collect all distinct values of an annotation property across every class.

    Args:
        prop: The name of the annotation property to gather.

    Returns:
        A list of the unique annotation values found across all ontology classes.
    """
    proplist = []
    for c in onto.classes():
        if c.name == "Thing":
            continue
        proplist.extend(getattr(c, prop))
    return list(set(proplist))


def create_acronym(text) -> str:
    """Generate a unique upper-case acronym from a camel-case name.

    Letters are taken from each capitalised word, extending the acronym until it no longer collides with an existing acronym in the ontology.

    Args:
        text: The camel-case text (e.g. a model name) to build an acronym from.

    Returns:
        An upper-case acronym that is unique among existing ontology acronyms.
    """
    existing_acronyms = get_all_annotations("acronym")
    # Split the text into words based on uppercase letters
    words = re.findall(r"[A-Z][^A-Z]*", text)
    index = 1  # Start from the first letter

    # Initially create an acronym using the first letter of each word
    acronym = "".join(word[0] for word in words)

    # Keep adding letters until the acronym is unique
    while acronym in existing_acronyms:
        acronym = "".join(word[: index + 1] if len(word) > index else word for word in words)
        index += 1

    return acronym.upper()


# Search Ontology  #
