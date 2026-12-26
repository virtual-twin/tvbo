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
jansen_rit_model = ontology.get_model("JansenRit")
```

Author:
    Leon K. Martin (2023)

Copyright:
    Copyright (c) 2023 Charité Universitätsmedizin Berlin
"""

import ast
import collections
import functools
import re
import tempfile
from os.path import abspath, dirname, isfile, join, realpath
from typing import Union

import numpy as np
import owlready2
from owlready2 import default_world, get_ontology, set_render_func

from tvbo.specify import datamodel as tvbo_datamodel
from tvbo.explore.ontology import query as _query_mod

# %%

ROOT_DIR = abspath(join(abspath(dirname(__file__)), ".."))
np.random.seed(1312)

functional_models = [
    # "CakanObermayer",
    "CoombesByrne",
    "CoombesByrne2D",
    "DumontGutkin",
    "Epileptor2D",
    "Epileptor5D",
    "EpileptorRestingState",
    "GastSchmidtKnosche_SD",
    "GastSchmidtKnosche_SF",
    "Generic2dOscillator",
    "GenericLinear",
    "Hopfield",
    "JansenRit",
    "KIonEx",
    "Kuramoto",
    "LarterBreakspear",
    "MontbrioPazoRoxin",
    "ReducedWongWang",
    "ReducedWongWangExcInh",
    "SupHopf",
    "WilsonCowan",
    "ZerlautAdaptationFirstOrder",
    # "ZerlautAdaptationSecondOrder",
    "ZetterbergJansen",
]


DATA_DIR = realpath(join(ROOT_DIR, "data"))
ONTO_DIR = join(DATA_DIR, "ontology")

ONTOLOGY_FILENAME = "tvb-o.owl"


def _loaded_ontology_path() -> str:
    """Absolute path of the ontology artifact this module parses."""
    return join(ONTO_DIR, ONTOLOGY_FILENAME)


def _assert_class_based(loaded_ontology) -> None:
    """Fail loudly when the parsed artifact cannot serve this module's class-based API.

    Every helper here — `search_class`, `.descendants()`, `get_property_annotation` — reads OWL classes and class axioms. The generated artifact `tvbo.owl` expresses the same knowledge as named individuals instead, so pointing this loader at it makes those helpers return empty results rather than raise, which surfaces downstream as a plausible but wrong answer. This check turns that silent mode into an error naming the file.
    """

    def _obo_count(entities) -> int:
        return sum(1 for e in entities if "obolibrary.org/obo/" in (getattr(e, "iri", "") or ""))

    if not _obo_count(loaded_ontology.classes()) and _obo_count(loaded_ontology.individuals()):
        raise RuntimeError(
            f"{_loaded_ontology_path()} carries its external ontology terms as named individuals, not OWL classes, "
            "so the class-based API here returns empty results instead of raising. Query the generated ontology's "
            "individuals and `tvbo:surrogate_of` triples directly, or load the class-based artifact."
        )


@functools.cache
def _load_ontology():
    """Parse the TVB-O ontology once and return it (memoised for the process).

    The parse is deferred to first real use, behind the lazy proxy below. The ontology is metadata only — consulted to fill in a missing specification or build a model, never needed to generate or run code — but parsing it at import made every `import tvbo` load the `.owl` file through the class modules that import this one. That is expensive, and it collided with JAX's GC callback badly enough to crash the kernel.

    The public surface is unchanged: `onto` still behaves like the loaded ontology for attribute access, item access, iteration and `with onto:`, `get_onto()` returns it, and `iri` and `namespace` stay importable module attributes, resolved lazily through PEP 562.
    """
    with open(_loaded_ontology_path(), encoding="utf-8") as f:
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
        return getattr(_load_ontology(), name)

    def __getitem__(self, key):
        return _load_ontology()[key]

    def __iter__(self):
        return iter(_load_ontology())

    def __enter__(self):
        return _load_ontology().__enter__()

    def __exit__(self, *exc):
        return _load_ontology().__exit__(*exc)

    def __repr__(self):
        is_loaded = _load_ontology.cache_info().currsize > 0
        return f"<TVB-O ontology (lazy proxy; loaded={is_loaded})>"


onto = _LazyOntologyProxy()


def __getattr__(name):  # PEP 562: resolve ontology-derived module attributes on demand.
    if name == "iri":
        return _load_ontology().base_iri
    if name == "namespace":
        loaded_ontology = _load_ontology()
        return loaded_ontology.get_namespace(loaded_ontology.base_iri)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# %% global functions


def get_onto() -> owlready2.namespace.Ontology:
    """Return the loaded TVB-O ontology object.

    Returns:
        The loaded `owlready2` ontology backing this module.
    """
    return _load_ontology()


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


def get_sorted_dict(class_list) -> dict:
    """Creates a dictionary from a list of ontology classes. The dictionary's keys are the class labels and its values are the class objects. The dictionary is sorted alphabetically based on its keys.

    Parameters:
        class_list (list): The list of ontology classes.

    Returns:
        dict: A sorted dictionary of class labels and their corresponding class objects.
    """
    d = dict()
    for s in class_list:
        d[s.label.first()] = s

    return collections.OrderedDict(
        sorted(
            d.items(),  # key=lambda i: i[0].lower()
        )
    )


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
    from tvbo.report.document.report import render_citation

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
        raise LookupError(f"No ontology entity is labelled {label!r} in {_loaded_ontology_path()}.")
    if len(tvbo_classes) == 1:
        tvbo_classes = tvbo_classes.first()
    return tvbo_classes


def search_in_model(
    search_str, model: owlready2.ThingClass, wildcards=True
) -> owlready2.ThingClass | list[owlready2.ThingClass] | None:
    """Search a model's descendant classes by label or definition for a search string.

    Args:
        search_str: The text to search for.
        model: The TVB model to search within, or its label string.
        wildcards: If True, wrap `search_str` in `*` wildcards; otherwise append the model's suffix to the search string.

    Returns:
        The single matching class when exactly one is found, `None` when none match, or the list of matching classes otherwise.
    """
    if isinstance(model, str):
        model = get_model(model)
    if wildcards:
        search_str = f"*{search_str}*"  # add wildcards
    else:
        search_str = f"{search_str}{get_model_suffix(model)}"
    label_search_result = list(onto.search(label=search_str, _case_sensitive=False))
    def_search = list(onto.search(definition=search_str, _case_sensitive=False))
    search = def_search + label_search_result
    overlap = intersection(list(model.descendants(include_self=False)), search)
    if len(overlap) == 1:
        return overlap[0]
    elif len(overlap) == 0:
        return None
    return overlap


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


def get_models(model_type="NMM", from_df=False) -> dict[str, owlready2.ThingClass]:
    """Retrieves all TVB-O models of a given type.

    Parameters:
        model_type (str, optional): The type of model to retrieve. Default is "NMM".
        from_df (bool, optional): If True, retrieves models from a dataframe. Default is False.

    Returns:
        dict: A dictionary of model labels and their corresponding ontology class objects.
    """
    if from_df:
        classes = onto.classes()
        models = dict()
        for cl in classes:
            if cl.name == "Thing":
                continue
            cl_type = get_type(cl)
            if cl_type == model_type:
                models[cl.label[0]] = cl
    else:
        models = dict()
        for NMM in onto.NeuralMassModel.subclasses():
            models[NMM.label.first()] = NMM

    return {m: k for m, k in models.items() if m in functional_models}


def get_model(label: str = "JansenRit", model_type="NMM", verbose=False) -> owlready2.ThingClass:
    """Retrieves a specific TVB-O model using its label.

    Parameters:
        label (str, optional): The label of the model to retrieve. Default is "JansenRit".
        model_type (str, optional): The type of model to retrieve. Default is "NMM".

    Returns:
        owlready2.ThingClass: The ontology class for the specified model.
    """
    if isinstance(label, owlready2.ThingClass):
        return label

    models = get_models(model_type=model_type)
    synonyms = dict()
    for model in models.values():
        for synonym in model.synonym:
            synonyms[synonym] = model

    if label in models.keys():
        NMM = models[label]
    elif label in synonyms.keys():
        NMM = synonyms[label]
    else:
        if verbose:
            print(f"Model {label} not found in {model_type} models.\n Valid models are {sorted(models.keys())}")
        return onto.NeuralMassModel()  # return empty NMM class
    default_world.full_text_search_properties.append(NMM)
    return NMM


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


def get_model_acronym(NMM) -> str | None:
    """Retrieves the acronym for a given TVB model.

    Parameters:
        NMM (owlready2.ThingClass or str): The TVB model to retrieve the acronym for.

    Returns:
        str: The acronym for the given TVB model.
    """
    if isinstance(NMM, str):
        NMM = get_model(NMM)

    return NMM.acronym.first()


def get_model_suffix(NMM) -> str:
    """Retrieves the suffix for a given TVB model, based on its acronym.

    Parameters:
        NMM (owlready2.ThingClass or str): The TVB model to retrieve the suffix for.

    Returns:
        str: The suffix for the given TVB model.
    """
    acr = get_model_acronym(NMM)
    if isinstance(acr, type(None)):
        acr = ""
        for char in NMM.label.first():
            if char.isupper() or char.isnumeric():
                acr += char

    return "_" + acr


def replace_suffix(cls) -> str:
    """Strip the model-specific suffix from an ontology class's label.

    The suffix is derived from the acronyms of the class's neural-mass-model, coupling, or data-type ancestors.

    Args:
        cls: The ontology class, or its label string to look up in the ontology.

    Returns:
        The class label with any matching ancestor suffix removed. The original label (or string) is returned when no suffix matches.
    """
    if isinstance(cls, str):
        clsearch = onto.search(label=cls).first()
        if isinstance(clsearch, type(None)):
            return cls
        cls = clsearch
    label = cls.label.first()
    if hasattr(cls, "ancestors"):
        ancestors = cls.ancestors()
    else:
        ancestors = [a for b in cls.is_a for a in b.ancestors()]
    acr_classes = onto.NeuralMassModel.descendants()
    acr_classes.update(onto.Coupling.descendants())
    acr_classes.update(onto.DataTypes.descendants())
    nmm_parents = intersection(ancestors, acr_classes)
    for nmm in nmm_parents:
        suffix = get_model_suffix(nmm)
        if suffix in cls.label.first():
            label = label.replace(suffix, "")
    return label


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


def get_model_parameters(NMM, return_as_dict=True) -> dict[str, owlready2.ThingClass] | list[owlready2.ThingClass]:
    """Retrieves the parameters for a given TVB model.

    Parameters:
        NMM (owlready2.ThingClass or str): The TVB model to retrieve the parameters for.

    Returns:
        dict: A dictionary of parameter labels and their corresponding ontology class objects.
    """
    if isinstance(NMM, str):
        NMM = get_model(NMM)
    get_model_suffix(NMM)
    if hasattr(NMM, "descendants"):
        parameters = sorted(
            [p for p in NMM.descendants() if onto.Parameter in p.is_a],
            key=lambda x: x.label,
        )
    else:
        parameters = sorted(
            NMM.has_parameter,
            key=lambda x: x.label,
        )

    if return_as_dict:
        parameters = get_sorted_dict(parameters)

    return {replace_suffix(p).replace(f"_{NMM.name}", ""): p for k, p in parameters.items()}


# TODO: add at least only_global in docstring
def get_model_coupling_terms(
    NMM, only_global=True, return_as_dict=True
) -> dict[str, owlready2.ThingClass] | list[owlready2.ThingClass]:
    """Retrieves the coupling terms for a given TVB model.

    Parameters:
        NMM (owlready2.ThingClass or str): The TVB model to retrieve the coupling terms for.

    Returns:
        dict: A dictionary of coupling term labels and their corresponding ontology class objects.
    """
    if isinstance(NMM, str):
        NMM = get_model(NMM)
    suffix = get_model_suffix(NMM)
    parameters = sorted(
        [td for td in NMM.descendants() if onto.CouplingTerm in td.is_a],
        key=lambda x: x.label,
    )
    if only_global:
        parameters = intersection(parameters, onto.GlobalConnectivity.descendants())

    if return_as_dict:
        parameters = get_sorted_dict(parameters)

    return {k.replace(suffix, ""): p for k, p in parameters.items()}


def get_model_constants(NMM, return_as_dict=True) -> dict[str, owlready2.ThingClass] | list[owlready2.ThingClass]:
    """Retrieve the constants for a given TVB model.

    Args:
        NMM: The TVB model to retrieve the constants for, or its label string.
        return_as_dict: If True, sort and key the constants by their label before suffix stripping.

    Returns:
        A dictionary mapping each suffix-stripped constant label to its ontology class object.
    """
    if isinstance(NMM, str):
        NMM = get_model(NMM)

    constants = sorted(
        [td for td in NMM.descendants() if onto.Constant in td.is_a],
        key=lambda x: x.label,
    )
    if return_as_dict:
        constants = get_sorted_dict(constants)

    return {replace_suffix(k): c for k, c in constants.items()}


def get_model_conditionals(NMM) -> dict[str, owlready2.ThingClass]:
    """Retrieve the conditional derived variables for a given TVB model.

    Args:
        NMM: The TVB model to retrieve the conditionals for, or its label string.

    Returns:
        A dictionary mapping each suffix-stripped conditional label to its ontology class object.
    """
    if isinstance(NMM, str):
        NMM = get_model(NMM)

    conditionals = intersection(
        list(NMM.descendants()),
        list(onto.ConditionalDerivedVariable.subclasses()),
    )
    conditionals = get_sorted_dict(conditionals)

    return {replace_suffix(k): c for k, c in conditionals.items()}


def get_model_functions(NMM) -> dict[str, owlready2.ThingClass]:
    """Retrieves the functions for a given TVB model.

    Parameters:
        NMM (owlready2.ThingClass or str): The TVB model to retrieve the functions for.

    Returns:
        dict: A dictionary of function labels and their corresponding ontology class objects.
    """
    if isinstance(NMM, str):
        NMM = get_model(NMM)
    suffix = get_model_suffix(NMM)
    functions = intersection(
        list(NMM.descendants()),
        list(onto.Function.subclasses()),
    )
    functions = get_sorted_dict(functions)

    return {k.replace(suffix, ""): f for k, f in functions.items()}


def get_model_derivatives(NMM, return_as_dict=True) -> dict[str, owlready2.ThingClass] | list[owlready2.ThingClass]:
    """Retrieves the derivatives for a given TVB model.

    Parameters:
        NMM (owlready2.ThingClass or str): The TVB model to retrieve the derivatives for.

    Returns:
        dict: A dictionary of derivative labels and their corresponding ontology class objects.
    """
    if isinstance(NMM, str):
        NMM = get_model(NMM)

    time_derivatives = sorted(
        [td for td in NMM.descendants() if onto.TimeDerivative in td.is_a],
        key=lambda x: x.label,
    )

    if return_as_dict:
        time_derivatives = get_sorted_dict(time_derivatives)

    return time_derivatives


def get_model_statevariables(NMM, return_as_dict=True) -> dict[str, owlready2.ThingClass] | list[owlready2.ThingClass]:
    """Retrieves the state variables for a given TVB model.

    Parameters:
        NMM (owlready2.ThingClass or str): The TVB model to retrieve the state variables for.
        return_as_dict (bool, optional): If True, returns the state variables as a dictionary. Default is True.

    Returns:
        dict: A dictionary of state variable labels and their corresponding ontology class objects.
    """
    if isinstance(NMM, str):
        NMM = get_model(NMM)

    SV = sorted(
        intersection(list(NMM.subclasses()), list(onto.StateVariable.subclasses())),
        key=lambda x: x.label,
    )
    if return_as_dict:
        SV = get_sorted_dict(SV)
    return {replace_suffix(k): p for k, p in SV.items()}


def get_default_values(NMM, tvb_name=False, class_as_key=False) -> dict[str, float | bool | int]:
    """Retrieves the default values for a given TVB model's parameters.

    Parameters:
        NMM (owlready2.ThingClass or str): The TVB model to retrieve the default values for.
        tvb_name (bool, optional): If True, uses the TVB name for the parameter. Default is False.

    Returns:
        dict: A dictionary of parameter names and their default values.
    """
    if isinstance(NMM, str):
        NMM = get_model(NMM)
    # TODO: suff not used, remove?
    get_model_suffix(NMM)
    values = dict()
    parameters = get_model_parameters(NMM)
    parameters.update(get_model_constants(NMM))
    # Default to zero for single-node evaluation; names derived from the model so any naming works.
    coupling_input_names = list(get_model_coupling_terms(NMM, return_as_dict=True).keys())
    for k, v in parameters.items():
        if tvb_name:
            k = v.tvbSourceVariable.first()
        if class_as_key:
            k = v
        else:
            k = replace_suffix(k)
        str_val = v.value.first() if onto.Constant in v.is_a else v.defaultValue.first()
        if str_val == "True":
            values[k] = True
        elif str_val == "False":
            values[k] = False
        else:
            values[k] = float(str_val)

        if onto.NeuralMassModel in v.is_a:
            values["local_coupling"] = 0
            for cn in coupling_input_names:
                values[cn] = 0

    return values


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
        cls = _query_mod.search_by_label(str(cls))[0]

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


def read_number(text: str) -> int | float:
    """The number *text* states: a literal as written, else the value of an arithmetic of constants such as `pi * 2.0`, read as mathematics and never run as Python.

    Raises:
        TypeError: If the expression holds a symbol, so it states no number.
        ValueError: If *text* is not mathematics.
    """
    from tvbo.specify.equations.text import sympify

    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return float(sympify(text))


def get_range(variable, return_array=False) -> tuple | np.ndarray:
    """Retrieves the range for a given ontology variable.

    Parameters:
        variable (owlready2.ThingClass or str): The ontology variable to retrieve the range for.
        return_array (bool, optional): If True, returns the range as an array. Default is False.

    Returns:
        tuple or numpy.ndarray: The range for the given ontology variable.
    """
    if isinstance(variable, str):
        vrange = variable
        return tuple(val.strip() for val in vrange.replace("lo=", "").replace("hi=", "").replace("step=", "").split(","))
    else:
        vrange = variable.range.first()

    if onto.Constant in variable.is_a:
        value = variable.value.first()
        return value, value, 0

    if isinstance(vrange, type(None)):
        vrange = variable.stateVariableRange.first()
        if not isinstance(vrange, type(None)) and vrange != "":
            # Clean the format before splitting
            vrange = vrange.replace("lo=", "").replace("hi=", "").replace("step=", "")
            vrange = vrange.split(",")
            if vrange:
                return tuple(read_number(v.strip()) for v in vrange)
        else:
            lo = (
                variable.defaultValue.first()
                if not isinstance(variable.defaultValue.first(), type(None)) and variable.defaultValue.first() != "None"
                else 1e-100
            )
            hi = (
                variable.defaultValue.first()
                if not isinstance(variable.defaultValue.first(), type(None)) and variable.defaultValue.first() != "None"
                else 1e100
            )
            return lo, hi, 0.0001
    vrange = vrange.replace("lo=", "").replace("hi=", "").replace("step=", "").split(",")

    vrange = [r.strip() for r in vrange]
    if vrange == ["None"] or vrange == [""]:
        return None

    vrange[0] = float(vrange[0].replace("=", "").replace("lo", "").strip()) if vrange[0] != "None" else -1e100
    vrange[1] = float(vrange[1].replace("=", "").replace("hi", "").strip()) if vrange[1] != "None" else 1e100
    step = vrange[2].replace("=", "").replace("step", "").strip()
    step = float(step) if step != "None" else 1
    if return_array:
        return np.arange(vrange[0], vrange[1], step)
    else:
        return vrange[0], vrange[1], step


def find_variables(var, model, type="all", include_synonyms=False) -> owlready2.ThingClass | None:
    """The class of a TVB model's variable.

    Args:
        var: The variable's name.
        model: The model's class, or its name.
        type: Narrows the search to one kind of variable; `"all"` searches every kind.
        include_synonyms: Whether a synonym counts as the name.

    Returns:
        The class found, or None. Of several, the one whose label is the name followed by an underscore, the shortest where that leaves more than one.
    """
    if isinstance(model, str):
        model = get_model(model)

    named = list(onto.search(label=f"{var}*"))
    if include_synonyms:
        named += list(onto.search(synonym=f"{var}*"))
    found = intersection(model.descendants(include_self=False), named)
    if type != "all":
        found = intersection(found, onto.search(label=f"{type}*").subclasses())
    if len(found) == 1:
        return found[0]
    qualified = [label for cls in found if (label := str(cls.label.first())).startswith(f"{var}_")]
    return onto[min(qualified, key=len)] if qualified else None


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


def import_model(
    model_metadata: Union[str, dict, "tvbo_datamodel.Dynamics", "tvbo_datamodel.SimulationExperiment"],
    model_name: str | None = None,
) -> owlready2.ThingClass:
    """Import a model from metadata into the ontology.

    Creates ontology subclasses for state variables, parameters, derived variables, and output transforms.

    Args:
        model_metadata: A Dynamics, SimulationExperiment, dict, or path to a YAML file.
        model_name: Name to use for the created ontology class.

    Returns:
        owlready2.entity.ThingClass: The created ontology model class.
    """
    from tvbo.classes import equation as equations

    model_data = None
    if isinstance(model_metadata, str) and isfile(model_metadata):
        from tvbo.specify.sources import yaml_loader

        experiment_metadata = yaml_loader.load(model_metadata, tvbo_datamodel.SimulationExperiment)
        model_data = experiment_metadata.model
    elif isinstance(model_metadata, tvbo_datamodel.Dynamics):
        model_data = model_metadata
    elif isinstance(model_metadata, tvbo_datamodel.SimulationExperiment):
        model_data = model_metadata.model
    elif isinstance(model_metadata, dict):
        model_data = tvbo_datamodel.Dynamics(**model_metadata)

    if model_name is None:
        model_name = str(model_data.name)

    if ontoclass := onto.search_one(label=model_name):
        return ontoclass

    acr = create_acronym(model_name)
    model_suffix = f"_{acr}"

    def _create_subclass(name, base_class, properties, parent_class):
        with onto:
            new_class = type(name, (parent_class, base_class), {})
            for prop_name, prop_value in properties.items():
                if prop_value is not None:
                    getattr(new_class, prop_name).append(prop_value)
            return new_class

    # Create the main model class in the ontology
    with onto:
        model_class = type(
            model_name,
            (onto.NeuralMassModel,),
            {
                "label": model_name,
                "definition": model_name,
                "acronym": acr,
            },
        )

    # State variables
    for sv in model_data.state_variables.values():
        properties = {
            "label": sv.name + model_suffix,
            "symbol": str(sv.name),
            "stateVariableRange": (f"lo={sv.domain.lo}, hi={sv.domain.hi}" if sv.domain else ""),
        }
        # A clamped domain (enforce='clamp') is the modern equivalent of the former dedicated boundaries slot; export it as stateVariableBoundaries.
        from tvbo.utils import domain_enforcement

        _dom = sv.domain
        if _dom and domain_enforcement(_dom) == "clamp":
            properties["stateVariableBoundaries"] = f"lo={_dom.lo}, hi={_dom.hi}"

        sv_class = _create_subclass(sv.name + model_suffix, onto.StateVariable, properties, model_class)
        if sv.coupling_variable:
            model_class.has_cvar.append(sv_class)

        if sv.equation.rhs:
            td_name = sv.name + "_dot" + model_suffix
            td_class = _create_subclass(
                td_name,
                onto.TimeDerivative,
                {
                    "label": td_name,
                    "value": str(sv.equation.rhs),
                    "symbol": str(sv.equation.lhs) if sv.equation.lhs else str(sv.name),
                },
                sv_class,
            )
            # Link the state variable to its time derivative so consumers that read sv.has_derivative (e.g. class2metadata / from_ontology) work.
            with onto:
                sv_class.has_derivative.append(td_class)

        with onto:
            model_class.has_state_variable.append(sv_class)

    # Parameters
    from tvbo.utils import is_array_valued

    for k, p in model_data.parameters.items():
        properties = {
            "label": k + model_suffix,
            "symbol": getattr(p, "symbol", str(k)),
            "definition": str(p.description),
            # Array-valued constants (list/tuple/ndarray) have no scalar default — fall back to p.default rather than float()-ing the array.
            "defaultValue": (p.default if is_array_valued(p.value) else float(p.value)),
            "range": (f"lo={p.domain.lo}, hi={p.domain.hi}, step={p.domain.step}" if p.domain else ""),
        }
        p_class = _create_subclass(k + model_suffix, onto.Parameter, properties, model_class)
        model_class.has_parameter.append(p_class)

    # Derived parameters
    for dp in model_data.derived_parameters.values():
        properties = {
            "label": dp.name + model_suffix,
            "equation": str(dp.equation.rhs),
            "value": str(dp.equation.rhs),
            "symbol": str(dp.equation.lhs if dp.equation.lhs else dp.name),
        }
        _create_subclass(dp.name + model_suffix, onto.Function, properties, model_class)

    # Derived variables
    for dv in model_data.derived_variables.values():
        properties = {
            "label": dv.name + model_suffix,
            "equation": str(dv.equation.rhs),
            "value": str(dv.equation.rhs),
            "symbol": str(dv.equation.lhs if dv.equation.lhs else dv.name),
        }
        _create_subclass(dv.name + model_suffix, onto.Function, properties, model_class)

    # Outputs
    output_items = []
    if isinstance(model_data.output, list):
        output_items = [(name, model_data.derived_variables.get(name)) for name in model_data.output]
    elif isinstance(model_data.output, dict):
        output_items = list(model_data.output.items())

    for ot_name, ot in output_items:
        if ot is None:
            continue
        if not isinstance(ot_name, str):
            ot_name = str(ot.name) if hasattr(ot, "name") and ot.name else "output"
        if hasattr(ot, "equation") and ot.equation and ot.equation.rhs:
            eq_rhs = str(ot.equation.rhs)
            eq_lhs = str(ot.equation.lhs) if ot.equation.lhs else ot_name
        else:
            eq_rhs = ot_name
            eq_lhs = ot_name
        _create_subclass(
            ot_name + model_suffix,
            onto.Function,
            properties={
                "label": ot_name + model_suffix,
                "equation": eq_rhs,
                "value": eq_rhs,
                "symbol": eq_lhs,
            },
            parent_class=model_class,
        )

    # Coupling inputs; only the global ones are wired to the connectome.
    from tvbo.generate.printing.template_helpers import is_local_coupling

    for k, ci in model_data.coupling_inputs.items():
        c_class = _create_subclass(
            str(k),
            onto.CouplingTerm,
            {"label": str(k)},
            model_class,
        )
        if not is_local_coupling(str(k), ci):
            c_class.is_a.append(onto.GlobalConnectivity)

    equations.update_mathematical_relationships(model_class)

    if references := model_data.has_reference:
        try:
            references = ast.literal_eval(references)
        except Exception:
            if isinstance(references, str):
                references = [references]
        with onto:
            for ref in references:
                if isinstance(ref, str):
                    ref = onto.search_one(label=str(ref))
                if ref is not None:
                    model_class.has_reference.append(ref)

    return model_class
