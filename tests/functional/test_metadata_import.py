"""Test importing a minimal Dynamics into the ontology via `import_model`."""

from tvbo.explore.ontology.loading import onto
from tvbo.specify import datamodel as dm
from tvbo.specify.sources.ontology_curation import import_model


def test_import_minimal_dynamics_into_ontology():
    # Minimal one-state, one-parameter model constructed via kwargs
    sv = dm.StateVariable(
        name="X",
        equation=dm.Equation(lhs="X", rhs="-a*X"),
        domain=dm.Range(lo=-1.0, hi=1.0),
        initial_value=0.1,
    )
    param_a = dm.Parameter(name="a", value=0.5)
    dyn = dm.Dynamics(
        name="ToyModel",
        state_variables={"X": sv},
        parameters={"a": param_a},
    )

    oc = import_model(dyn, model_name="ToyModel")
    assert oc is not None

    oc2 = onto.search_one(label="ToyModel")
    assert oc2 is not None, "Imported class should be found in ontology by label"
