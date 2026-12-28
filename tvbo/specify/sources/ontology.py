"""Records filled from the ontology: the metadata, parameters and equations of a model, coupling, stimulus or observation as its class states them."""

import functools
import inspect
import logging
from importlib.metadata import packages_distributions
from importlib.metadata import version as distribution_version
from types import FunctionType
from typing import Any

import sympy as sp
from sympy import IndexedBase, Symbol
from sympy.core.symbol import symbols

from tvbo.explore.ontology import owl as ontology
from tvbo.explore.ontology.loading import onto
from tvbo.explore.ontology.model_parts import (
    get_default_values,
    get_model_conditionals,
    get_model_coupling_terms,
    get_model_functions,
    get_model_statevariables,
    get_models,
    replace_suffix,
)
from tvbo.specify import datamodel as tvbo_datamodel
from tvbo.specify.datamodel import DerivedVariable, Equation, Parameter
from tvbo.specify.equations.dependencies import sort_equations_by_dependencies
from tvbo.specify.sources.ontology_text import get_range, symbolic_model_equations, sympify_value


def functioninstance2metadata(function_instance, **kwargs):
    """Normalize a function/ontology instance into datamodel kwargs.

    - For Python callables: infer arguments/parameters, capture source code, record the callable's module and qualified name, and list the installed distribution that provides its module, pinned to its installed version, in the function's ``environment``, unless that distribution is tvbo itself.
    - For ontology instances: map fields from the ontology to datamodel shape.
    """
    # Python callable path
    if isinstance(function_instance, FunctionType) or callable(function_instance):
        signature = inspect.signature(function_instance)
        arguments = {name: {"name": name} for name, param in signature.parameters.items() if param.default == inspect._empty}
        parameters = {
            name: {"name": name, "value": param.default}
            for name, param in signature.parameters.items()
            if param.default != inspect._empty and isinstance(param.default, (int, float))
        }

        # Base kwargs shared for callables
        merged = {
            **kwargs,
            "name": getattr(function_instance, "__name__", None) or kwargs.get("name"),
            "arguments": arguments,
            "equation": {"parameters": parameters},
        }

        # Capture source code when available
        if hasattr(function_instance, "__code__"):
            try:
                source_code = inspect.getsource(function_instance)
            except OSError:
                source_code = None
        else:
            source_code = None
        merged["source_code"] = source_code.strip() if isinstance(source_code, str) else None

        module_name = getattr(function_instance, "__module__", None)
        # The dotted name the callable resolves by, one part at a time
        merged["callable"] = {"module": module_name, "name": getattr(function_instance, "__qualname__", merged["name"])}
        distributions = set(packages_distributions().get(module_name.split(".")[0], [])) if module_name else set()
        # None for stdlib, local and interactive modules; several for a namespace package
        if len(distributions) == 1 and "tvbo" not in distributions:
            (distribution,) = distributions
            environment = kwargs.get("environment") or {}
            environment = {
                "name": merged["name"],
                **(environment.model_dump(exclude_none=True) if hasattr(environment, "model_dump") else environment),
            }
            environment["requirements"] = [
                *(environment.get("requirements") or []),
                tvbo_datamodel.SoftwareRequirement(
                    name=distribution,
                    version_spec=f"=={distribution_version(distribution)}",
                    modules=[module_name],
                ),
            ]
            merged["environment"] = environment

        return merged

    # Ontology instance path
    return {
        **kwargs,
        "name": function_instance.name,
        "acronym": function_instance.acronym.first(),
        "arguments": {
            arg.prefLabel.first(): {
                "name": arg.prefLabel.first(),
                "unit": arg.unit.first(),
            }
            for arg in function_instance.has_argument
        },
        "equation": {
            "rhs": function_instance.equation.first(),
            "parameters": {
                p.prefLabel.first(): {
                    "name": p.prefLabel.first(),
                    "value": p.defaultValue.first(),
                }
                for p in function_instance.has_parameter
            },
        },
    }


logger = logging.getLogger(__name__)


def get_symbolic_coupling(coupling_function) -> dict:
    """Get the symbolic coupling expressions for the given coupling function.

    Parameters:
        coupling_function (str or CouplingFunction): The coupling function to retrieve symbolic expressions for.

    Returns:
        dict: A dictionary containing the symbolic expressions for the pre and post functions.
              The keys are 'pre' and 'post', and the values are SymPy expressions.

    Raises:
        SomeException: Description of the exception raised, if any.
    """
    # Get the coupling function from the ontology
    if isinstance(coupling_function, str):
        coupling_function = ontology.get_coupling_function(coupling_function)

    # Get the pre and post functions from the ontology
    fpost = ontology.intersection(coupling_function.subclasses(), onto.Fpost.descendants())
    fpre = ontology.intersection(coupling_function.subclasses(), onto.Fpre.descendants())
    # Create symbolic expressions for the pre and post functions
    fpre = sympify_value(fpre[0]) if len(fpre) > 0 else Symbol("x_j")
    fpost = sympify_value(fpost[0]) if len(fpost) > 0 else Symbol("gx")
    return {"pre": fpre, "post": fpost}


def generate_global_coupling_function(pre_expr, post_expr, j_index_start=0):
    """Generate the global coupling function based on given pre and post expressions.

    :param pre_expr: The 'pre' sympy expression involving x_i and x_j.
    :param post_expr: The 'post' sympy expression involving gx.
    :return: The global coupling function as a sympy expression.
    """
    # Define necessary symbols
    g = IndexedBase("g")
    x = IndexedBase("x")
    i, j, N, gx = symbols("i j N gx")

    # x_i, x_j, N, gx, g_ij = sp.symbols("x_i x_j N gx g_ij")

    gx_sum = sp.Sum(
        g[i, j] * pre_expr.subs({"x_j": x[j], "x_i": x[i]}),
        (j, j_index_start, N - (1 - j_index_start)),
    )

    post_with_gx = post_expr.subs({gx: gx_sum})

    # Return the expression without additional simplification
    return post_with_gx


def get_parameters(CF):
    """Extract parameter metadata from a coupling function ontology class.

    Args:
        CF: A coupling function name or an owlready2 ontology class. If a string is given, it is first resolved to the corresponding ontology class via the ontology registry.

    Returns:
        A mapping from each ontology parameter to a dict of its properties:
        `domain` (with `lo`, `hi`, and `step`), `value`, `definition`,
        `label`, and `name`.
    """
    if isinstance(CF, str):
        CF = ontology.get_coupling_function(CF)

    parameters = {}
    for p in CF.has_parameter:
        param_props = {"domain": {}}
        (
            param_props["domain"]["lo"],
            param_props["domain"]["hi"],
            param_props["domain"]["step"],
        ) = get_range(p) if get_range(p) else ("-inf", "inf", "0.001")
        param_props["value"] = (
            float(p.defaultValue.first()) if len(p.defaultValue) > 0 and p.defaultValue.first() != "None" else 0
        )
        param_props["definition"] = p.definition.first()
        param_props["label"] = replace_suffix(p.label.first())
        param_props["name"] = p.name
        parameters[p] = param_props
    return parameters


def coupling_class2metadata(ontoclass, metadata, overwrite: bool = False):
    """Populate coupling metadata from an ontology class.

    If overwrite is False (default), only fill missing fields.
    If overwrite is True, always set name and pre/post expressions.
    Parameters are added if missing; existing parameter value/description are only filled if missing regardless of overwrite.
    """
    try:
        if overwrite or not getattr(metadata, "name", None):
            metadata.name = ontoclass.label.first()
    except Exception:
        pass

    try:
        eqs = get_symbolic_coupling(ontoclass)
    except Exception:
        eqs = None
    if eqs:
        if overwrite or getattr(metadata, "pre_expression", None) is None:
            metadata.pre_expression = Equation(rhs=str(eqs["pre"]))
        if overwrite or getattr(metadata, "post_expression", None) is None:
            metadata.post_expression = Equation(rhs=str(eqs["post"]))

    for param in get_parameters(ontoclass).values():
        label = param["label"]
        if label not in metadata.parameters:
            metadata.parameters[label] = Parameter(
                name=param["label"],
                value=param["value"],
                description=param["definition"],
            )
        else:
            if getattr(metadata.parameters[label], "value", None) is None:
                metadata.parameters[label].value = param["value"]
            if getattr(metadata.parameters[label], "description", None) is None:
                metadata.parameters[label].description = param["definition"]


@functools.cache
def _available_neural_mass_models():
    """The ontology's neural-mass-model classes, resolved and memoised on first use.

    Kept lazy so importing this module (through ``import tvbo``) does not force the ontology to load — it is only needed to validate/build models from the ontology.
    """
    return set(get_models().values())


def ontology_class(name):
    """The ontology neural mass model labelled *name*, or ``None``.

    Restricted to that branch on purpose: the ontology holds classes of every kind under one label space, and a model must not be filled from a coupling function or an integrator that happens to share its name.
    """
    if not name:
        return None
    found = onto.search_one(label=str(name))
    return found if found in _available_neural_mass_models() else None


def populate_from_ontology(model, ontoclass, **kwargs):
    """Fill *model*'s unset schema fields from *ontoclass*.

    The one implementation behind both ways in: `Dynamics.from_ontology`, which is handed the class, and `enrich(source="ontology")`, which resolves it from what the model names. Nothing runtime-only is written, so the model stays serializable.
    """
    dynamics_class2metadata(ontoclass, model)
    update_parameters(model, ontoclass, **kwargs)


def order_by_equations(derived_variables, dependent_equations):
    """Orders the `derived_variables` dictionary based on the key order of the `dependent_equations` dictionary.

    Parameters:
    derived_variables (dict): Dictionary to be ordered.
    dependent_equations (dict): Dictionary providing the key order for sorting.

    Returns:
    dict: A new dictionary ordered by the key order from `dependent_equations`.
    """
    dependency = {k.replace("dot", ""): v for k, v in dependent_equations.items()}
    # Order derived_variables based on the order in dependent_equations
    ordered_dict = {k: derived_variables[k] for k in dependency if k in derived_variables}

    return ordered_dict


def update_parameters(metadata, ontoclass, verbose=0, only_used=True, **kwargs):
    """Update a model's parameters from the ontology.

    As in `dynamics_class2metadata`, every model name is bound as a plain `Symbol` first, so `e` and `I` are not read as Euler's number and the imaginary unit and their parameters silently lost.

    Parameters
    ----------
    metadata : Dynamics
        Model metadata to update
    ontoclass : owlready2.ThingClass
        Ontology class
    verbose : int
        Verbosity level
    only_used : bool
        If True (default), only add parameters that are referenced in equations.
        If False, add all parameters from ontology (legacy behavior).
    **kwargs : dict
        Parameter overrides
    """
    # Collect all symbols used in equations if only_used=True
    used_symbols = set()
    if only_used:
        from tvbo.specify.equations.expression import parse_eq

        all_names: set[str] = set()
        eq_dicts = [
            getattr(metadata, "parameters", {}),
            getattr(metadata, "state_variables", {}),
            getattr(metadata, "derived_variables", {}),
            getattr(metadata, "derived_parameters", {}),
        ]
        for eq_dict in eq_dicts:
            all_names.update(str(k) for k in eq_dict.keys())
        # Also include ontology parameter labels so they aren't shadowed
        for k in get_default_values(ontoclass, class_as_key=True):
            label = replace_suffix(k.label.first())
            all_names.add(label)
            all_names.update(k.synonym + k.symbol)
        local_dict = {n: Symbol(n) for n in all_names}

        for eq_dict in eq_dicts:
            for item in eq_dict.values():
                if hasattr(item, "equation") and item.equation and hasattr(item.equation, "rhs"):
                    expr = parse_eq(item.equation, local_dict=local_dict)
                    used_symbols.update(str(s) for s in expr.free_symbols)

    for k, v in get_default_values(ontoclass, class_as_key=True).items():
        label = replace_suffix(k.label.first())

        # Skip if only_used=True and this parameter isn't referenced in equations
        if only_used and label not in used_symbols:
            # Also check synonyms/symbols
            if not any(syn in used_symbols for syn in (k.synonym + k.symbol)):
                continue

        if range := get_range(k):
            lo, hi, step = range
            domain = tvbo_datamodel.Range(lo=lo, hi=hi, step=step)
        else:
            domain = None

        if label not in metadata.parameters and not any(synonym in metadata.parameters for synonym in k.synonym + k.symbol):
            if verbose > 0:
                logger.debug("using parameter %s from the ontology", label)
            metadata.parameters.update(
                {
                    label: tvbo_datamodel.Parameter(
                        name=label,
                        value=kwargs.get(k, v),
                        description=ontology.get_def(k, mode="short").replace("\n", " "),
                        domain=domain,
                        definition=k.definition.first(),
                    )
                }
            )

        if label in metadata.parameters:
            if metadata.parameters[label].description is None:
                metadata.parameters[label].description = ontology.get_def(k, mode="short").replace("\n", " ")

            if metadata.parameters[label].unit is None:
                metadata.parameters[label].unit = k.has_unit.first().name if k.has_unit else k.unit.first()

            if metadata.parameters[label].value is None:
                metadata.parameters[label].value = k.defaultValue.first()


def _clamp_domain(rng):
    """Mark a bounds Range as a hard clamp (``enforce='clamp'``) and return it.

    Folds a legacy ``boundaries`` Range into the unified ``domain`` representation:
    ``boundaries`` always meant "clamp the trajectory to [lo, hi]", which is now expressed as a ``domain`` with ``enforce='clamp'``. Returns None unchanged.
    """
    if rng is None:
        return None
    try:
        rng.enforce = "clamp"
    except (AttributeError, ValueError):
        pass
    return rng


def fold_range_boundaries(rng, boundaries):
    """Fold a descriptive range + hard-clamp boundaries into ``(domain, distribution)``.

    Mirrors ``adapters.tvb`` so ontology / programmatic imports match file ingestion: the clamp (``boundaries``) becomes the enforced ``domain``; the descriptive range (the IC-sampling support) is preserved as the sampling ``distribution`` — but only when it differs from the clamp, since an identical clamp already conveys it. With no clamp, the descriptive range is the (unenforced) ``domain`` and there is no separate distribution. ``rng``/``boundaries`` are ``Range`` objects or ``None``.
    """
    if boundaries is None:
        return rng, None
    domain = _clamp_domain(boundaries)
    distribution = None
    if rng is not None and (rng.lo, rng.hi) != (boundaries.lo, boundaries.hi):
        distribution = tvbo_datamodel.Distribution(domain=rng)
    return domain, distribution


def dynamics_class2metadata(ontoclass: Any, metadata: Any):
    """Populate a `Dynamics` metadata object from an owlready2 ontology class.

    Fills in description, state variables (with equations, boundaries, and coupling-variable flags), derived variables, and parameters by querying the TVB-O ontology for the corresponding semantic annotations.

    Every name in the model is put into a `local_dict` as a plain `Symbol` before any equation is parsed. Without it, sympy reads `e` as Euler's number and `I` as the imaginary unit, so neither turns up in `free_symbols` and the parameters behind them are dropped in silence. An ontology coupling term is added only where a state equation actually requires it.

    Args:
        ontoclass: The owlready2 class to read from.
        metadata: The `Dynamics` instance to populate in place.
    """
    if not metadata.description:
        metadata.description = ontology.get_def(ontoclass, mode="long")
    dependent_equations = sort_equations_by_dependencies(symbolic_model_equations(ontoclass))
    state_variables = get_model_statevariables(ontoclass)

    functions = order_by_equations(get_model_functions(ontoclass), dependent_equations)

    for k, v in state_variables.items():
        range = get_range(v)

        if v.stateVariableBoundaries:
            boundary = get_range(v.stateVariableBoundaries.first())
            boundaries = tvbo_datamodel.Range(lo=boundary[0], hi=boundary[1])
        else:
            boundaries = None

        # Kept as the sampling distribution when a clamp exists, mirroring the file and adapter paths.
        sv_range = (
            tvbo_datamodel.Range(lo=float(range[0]), hi=float(range[1]))
            if range and range[0] is not None and range[1] is not None
            else None
        )
        _sv_domain, _sv_distribution = fold_range_boundaries(sv_range, boundaries)

        td = v.has_derivative.first()
        if k not in metadata.state_variables:
            metadata.state_variables.update(
                {
                    k: tvbo_datamodel.StateVariable(
                        name=k,
                        equation=tvbo_datamodel.Equation(
                            lhs=td.symbol.first(),
                            rhs=td.value.first().replace("numpy.", "").replace("np.", ""),
                        ),
                        description=ontology.get_def(v),
                        domain=_sv_domain,
                        distribution=_sv_distribution,
                        coupling_variable=v in ontoclass.has_cvar,
                    )
                }
            )
        elif k in metadata.state_variables:
            state_var = metadata.state_variables[k]
            updates = {
                "equation": state_var.equation
                or tvbo_datamodel.Equation(
                    lhs=td.symbol.first(),
                    rhs=td.value.first().replace("numpy.", "").replace("np.", ""),
                ),
                "description": state_var.description or ontology.get_def(v),
                # An ontology-declared clamp (stateVariableBoundaries) is the operative constraint, so it wins over a pre-existing descriptive (unenforced) domain — consistent with how the file loader folds boundaries → domain+enforce=clamp. The descriptive range is kept as the sampling distribution (a pre-existing distribution takes precedence).
                "domain": _sv_domain or state_var.domain,
                "distribution": state_var.distribution or _sv_distribution,
                "coupling_variable": state_var.coupling_variable or (v in ontoclass.has_cvar),
            }

            for attr, value in updates.items():
                setattr(state_var, attr, value)

    # Update parameters AFTER state_variables are populated so that update_parameters can parse their equations and determine which ontology parameters are actually used.
    update_parameters(metadata, ontoclass)

    from sympy import Symbol

    from tvbo.specify.equations.expression import parse_eq

    # First pass: collect all known symbol names to build local_dict
    known_names = (
        set(metadata.parameters.keys())
        | set(metadata.state_variables.keys())
        | set(metadata.derived_variables.keys())
        | set(metadata.derived_parameters.keys())
        | set(functions.keys())
    )
    # Add coupling terms from ontology
    onto_coupling_terms = get_model_coupling_terms(ontoclass, only_global=False)
    known_names |= set(onto_coupling_terms.keys())

    local_dict = {name: Symbol(name) for name in known_names}

    required_symbols = set()
    for sv in metadata.state_variables.values():
        if sv.equation and sv.equation.rhs:
            try:
                eq = parse_eq(sv.equation, local_dict=local_dict)
                required_symbols.update(str(s) for s in eq.free_symbols)
            except Exception:
                pass

    # Already defined symbols (no need to fetch from ontology)
    defined_symbols = (
        set(metadata.parameters.keys())
        | set(metadata.state_variables.keys())
        | set(metadata.derived_variables.keys())
        | set(metadata.derived_parameters.keys())
        | set(metadata.output.keys() if isinstance(metadata.output, dict) else [])
    )

    # Only add ontology functions if they are required but not yet defined
    for k, v in functions.items():
        if k in required_symbols and k not in defined_symbols:
            metadata.derived_variables.update(
                {
                    k: tvbo_datamodel.DerivedVariable(
                        name=k,
                        equation=tvbo_datamodel.Equation(
                            lhs=v.symbol.first(),
                            rhs=v.value.first().replace("numpy.", "").replace("np.", ""),
                        ),
                        description=v.definition.first(),
                    )
                }
            )

    for condpar in get_model_conditionals(ontoclass).values():
        name = replace_suffix(condpar)
        # Only add conditional if it's required but not yet defined
        if name in required_symbols and name not in defined_symbols:
            val = sympify_value(condpar)
            metadata.derived_variables.update(
                {
                    name: DerivedVariable(
                        name=name,
                        symbol=condpar.symbol.first(),
                        equation=tvbo_datamodel.Equation(
                            lhs=name,
                            conditionals=[
                                tvbo_datamodel.ConditionalBlock(condition=condtion, expression=expr)
                                for expr, condtion in val.args
                            ],
                        ),
                    )
                }
            )

    # Only the ontology coupling terms the state equations actually name.
    for k in onto_coupling_terms:
        if k in required_symbols and k not in metadata.coupling_inputs:
            metadata.coupling_inputs[k] = tvbo_datamodel.CouplingInput(name=k)

    for r in ontoclass.has_reference:
        if r.name not in metadata.references:
            metadata.references.append(r.name)


def stimulus_class2metadata(ontoclass):
    """Build `Stimulus` metadata from an ontology stimulus class.

    Reads the class's defining equation. The class name (identifier) and definition become the stimulus label and description, and every descendant `Parameter` is added with its default value and definition.

    Args:
        ontoclass: An owlready2 stimulus class whose `value`, `definition` and parameter descendants describe the perturbation.

    Returns:
        A datamodel `Stimulus` populated with the equation and parameters read from the ontology class.
    """
    onto_eq = ontoclass.value.first()
    metadata = tvbo_datamodel.Stimulus(label=ontoclass.name, description=ontoclass.definition.first())
    metadata.equation = tvbo_datamodel.Equation(rhs=onto_eq)
    parameters = ontology.intersection(
        ontoclass.descendants(include_self=False),
        onto.Parameter.descendants(include_self=False),
    )
    for p in parameters:
        pname = replace_suffix(p)
        metadata.parameters.update(
            {
                pname: tvbo_datamodel.Parameter(
                    name=pname,
                    value=p.defaultValue.first(),
                    description=p.definition.first(),
                )
            }
        )
    return metadata
