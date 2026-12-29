"""Adds a model and the relations of its equations to the ontology."""

import ast
import logging
from os.path import isfile
from typing import Union

import owlready2

from tvbo.explore.ontology.loading import onto
from tvbo.explore.ontology.model_parts import find_variables
from tvbo.explore.ontology.owl import create_acronym
from tvbo.specify import datamodel as tvbo_datamodel
from tvbo.specify.sources.ontology_text import symbolic_model_equations

logger = logging.getLogger(__name__)


def update_mathematical_relationships(model):
    """Refresh the ontology relationships implied by a model's equations.

    Walks every symbolic equation of the model and, for each free symbol, records the parameter / state-variable / derivative relationship between the symbol's class and the equation's class in the ontology. Equations that are `None` or not valid SymPy expressions are skipped with a message.

    Args:
        model: The model identifier whose relationships are updated.
    """
    for k, v in symbolic_model_equations(model).items():
        k_cls = find_variables(k, model)
        if k_cls is None:
            logger.warning('did not find "%s" in "%s"', k, model)
            continue

        # Handle cases where v might be None (e.g., for discrete maps with conditionals)
        if v is None:
            logger.debug('Skipping "%s" in "%s" - equation is None', k, model)
            continue

        # Check if v has free_symbols attribute (valid SymPy expression)
        if not hasattr(v, "free_symbols"):
            logger.debug('Skipping "%s" in "%s" - not a valid SymPy expression', k, model)
            continue

        for symbol in v.free_symbols:
            s_cls = find_variables(symbol.name, model)
            if s_cls is None:
                continue
            update_class_relationships(s_cls, k_cls)


def update_class_relationships(s_cls, k_cls):
    """Append the ontology `is_a` relations linking a variable to its equation.

    Within the ontology world, adds `is_parameter_in` / `is_state_variable_of` / `has_derivative` / `is_derivative_of` axioms between the source variable class and the equation class where they do not already exist, then de-duplicates each class's `is_a` list.

    Args:
        s_cls: The ontology class of the source variable (parameter, function, state variable, and similar).
        k_cls: The ontology class of the equation the variable appears in.
    """
    with onto:
        # Append relationships if they don't already exist
        if (
            onto.Parameter in s_cls.is_a or onto.Function in s_cls.is_a or onto.ConditionalDerivedVariable in s_cls.is_a
        ) and onto.is_parameter_in.some(k_cls) not in s_cls.is_a:
            s_cls.is_a.append(onto.is_parameter_in.some(k_cls))

        if onto.StateVariable in s_cls.is_a and onto.is_state_variable_of.some(k_cls) not in s_cls.is_a:
            s_cls.is_a.append(onto.is_state_variable_of.some(k_cls))

        if (
            onto.TimeDerivative in k_cls.is_a
            # and onto.has_derivative.some(k_cls) not in s_cls.is_a
        ):
            if s_cls in k_cls.is_a:
                s_cls.is_a.append(onto.has_derivative.some(k_cls))
                k_cls.is_a.append(onto.is_derivative_of.some(s_cls))

        # Ensure unique relationships
        s_cls.is_a = list(set(s_cls.is_a))
        k_cls.is_a = list(set(k_cls.is_a))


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
    from tvbo.specify.sources.ontology_curation import update_mathematical_relationships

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
        from tvbo.specify.elaboration.values import domain_enforcement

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
    from tvbo.specify.elaboration.values import is_array_valued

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
    from tvbo.specify.elaboration.coupling import is_local_coupling

    for k, ci in model_data.coupling_inputs.items():
        c_class = _create_subclass(
            str(k),
            onto.CouplingTerm,
            {"label": str(k)},
            model_class,
        )
        if not is_local_coupling(str(k), ci):
            c_class.is_a.append(onto.GlobalConnectivity)

    update_mathematical_relationships(model_class)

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
