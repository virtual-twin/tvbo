"""Every TVB-O term that a technique term TVB-O proposes to openMINDS points to is a described ``tvbo:Technique`` in ``ontology/tvb-o-axioms.ttl``.

Five of these terms are also individuals of ``tvbo:SimulationTask`` or ``tvbo:AnalysisObservable``. Backends name the simulation tasks they perform through ``tvbo:supportsTask``, so those terms keep their first type beside ``tvbo:Technique``.
"""

from __future__ import annotations

import pathlib

import pytest
from rdflib import Graph, Namespace
from rdflib.namespace import RDF, RDFS

TVBO = Namespace("https://w3id.org/tvbo/")
AXIOMS_PATH = pathlib.Path(__file__).resolve().parents[1] / "ontology" / "tvb-o-axioms.ttl"

TECHNIQUES = (
    "SimulationTechnique",
    "BrainNetworkModeling",
    "ElectromagneticForwardModeling",
    "HemodynamicForwardModeling",
    "InSilicoStimulation",
    "ParameterExploration",
    "NumericalContinuation",
    "BifurcationAnalysis",
    "LyapunovAnalysis",
    "SensitivityAnalysis",
    "GradientBasedOptimization",
    "EvolutionaryOptimization",
    "BayesianInference",
    "MarkovChainMonteCarloSampling",
    "SimulationBasedInference",
    "FunctionalConnectivityAnalysis",
    "DynamicFunctionalConnectivityAnalysis",
    "PowerSpectralAnalysis",
    "PermutationTest",
    "FalseDiscoveryRateControl",
    "KolmogorovSmirnovTest",
    "KernelDensityEstimation",
    "NonNegativeMatrixFactorization",
    "StructuralConnectomeConstruction",
)
"""The local name of the TVB-O IRI of each technique TVB-O proposes to openMINDS, in the order of the proposal."""

FIRST_TYPE = {
    "ParameterExploration": TVBO.SimulationTask,
    "GradientBasedOptimization": TVBO.SimulationTask,
    "NumericalContinuation": TVBO.SimulationTask,
    "BifurcationAnalysis": TVBO.SimulationTask,
    "LyapunovAnalysis": TVBO.AnalysisObservable,
}
"""The techniques that are also simulation tasks or analysis observables, with that type."""


@pytest.fixture(scope="module")
def axioms() -> Graph:
    return Graph().parse(AXIOMS_PATH, format="turtle")


@pytest.mark.parametrize("local", TECHNIQUES)
def test_term_is_a_described_technique(axioms, local):
    """The term is a ``tvbo:Technique`` with an English label and an English comment."""
    term = TVBO[local]
    assert (term, RDF.type, TVBO.Technique) in axioms
    for prop in (RDFS.label, RDFS.comment):
        assert any(value.language == "en" for value in axioms.objects(term, prop)), f"{local} has no English {prop}"


@pytest.mark.parametrize(("local", "first_type"), FIRST_TYPE.items())
def test_technique_keeps_its_first_type(axioms, local, first_type):
    """A technique that is also a simulation task or an analysis observable keeps that type."""
    assert (TVBO[local], RDF.type, first_type) in axioms


@pytest.mark.parametrize("module", ["axioms", "bifurcation", "coupling", "neuroml"])
def test_no_other_term_holds_the_label_of_a_technique(axioms, module):
    """A technique's label is its own, since the merged ontology is not built with a label two terms share."""
    labels = {str(label): term for local in TECHNIQUES for term in [TVBO[local]] for label in axioms.objects(term, RDFS.label)}
    terms = Graph().parse(AXIOMS_PATH.with_name(f"tvb-o-{module}.ttl"), format="turtle").subject_objects(RDFS.label)
    assert [(term, str(label)) for term, label in terms if labels.get(str(label), term) != term] == []
