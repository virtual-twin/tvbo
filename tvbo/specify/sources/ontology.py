"""Records filled from the ontology: the metadata, parameters and equations of a model, coupling, stimulus or observation as its class states them."""

import ast
import functools
import inspect
import logging
import re
from importlib.metadata import packages_distributions
from importlib.metadata import version as distribution_version
from os.path import isfile
from types import FunctionType
from typing import Any, Union

import numpy as np
import owlready2
import sympy as sp
from sympy import IndexedBase, Symbol
from sympy.core.basic import Basic
from sympy.core.symbol import symbols

from tvbo.explore.ontology import owl as ontology
from tvbo.explore.ontology.owl import create_acronym, onto
from tvbo.specify import datamodel as tvbo_datamodel
from tvbo.specify.datamodel import DerivedVariable, Equation, Parameter
from tvbo.specify.equations.dependencies import sort_equations_by_dependencies
from tvbo.specify.equations.symbols import BUILTIN_SHADOW, SymbolContext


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


coupling_variables = ["lrc", "short_range_coupling", "coupling", "lc_0", "c_0", "lc_1"]


def add_spaces_around_operators(expression):
    """Insert surrounding spaces around binary arithmetic operators in a string.

    Wraps each `+`, `-`, `*`, `/` or `%` operator in single spaces so the expression parses cleanly, while leaving the `**` power operator untouched.

    Args:
        expression: The equation string to normalise.

    Returns:
        The expression with spaces added around single-character operators.
    """
    # The lookarounds keep `**` intact while spacing every single-character operator.
    pattern = r"(?<!\*)[\+\-\*/%](?!\*)"
    return re.sub(pattern, r" \g<0> ", expression)


def unify_coupling_terms(eq_string):
    """Rewrite TVB-style coupling terms to the legacy `c_pop*` naming.

    Replaces indexed `coupling[i]` references and `local_range_coupling` with the legacy `c_pop0` / `c_pop1` / `local_coupling` names used elsewhere in the equation pipeline.

    Args:
        eq_string: The equation string to normalise.

    Returns:
        The equation string with coupling terms renamed.
    """
    # TODO: normalises TVB-imported equations (coupling[i]) to the legacy c_pop0/c_pop1 names. The model database now uses c_glob/c_glob0/…, so this should eventually emit c_glob* (the single-vs-indexed choice needs the model's coupling arity, not available at this string-rewrite stage).
    repl_dict = {
        "coupling[0]": "c_pop0",
        "coupling[0, :]": "c_pop0",
        "coupling[0,:]": "c_pop0",
        "coupling[1, :]": "c_pop1",
        "coupling[1,:]": "c_pop1",
        "coupling[1]": "c_pop1",
        "local_range_coupling": "local_coupling",
        # "lrc": "local_coupling",
    }
    for k, v in repl_dict.items():
        eq_string = eq_string.replace(k, v)
    return eq_string


def replace_acronyms(key, cls):
    """Strip model-acronym suffixes from a key.

    Removes the `_<acronym>` suffix contributed by each neural-mass-model ancestor of `cls`, yielding the bare variable name.

    Args:
        key: The name to strip acronym suffixes from.
        cls: The ontology class whose model ancestors provide the acronyms.

    Returns:
        The key with matching `_<acronym>` suffixes removed.
    """
    for c in ontology.intersection(
        list(ontology.onto.NeuralMassModel.descendants()),
        list(cls.ancestors()),
    ):
        a = c.acronym.first() if hasattr(c, "acronym") else ""
        if a:
            key = key.replace(f"_{a}", "")
    return key


def symbolic_model_functions(NMM, zero_coupling=False, **kwargs):
    """Return the model's auxiliary functions as SymPy expressions.

    Sympifies each non-derivative model function (skipping `numpy.exp`), optionally zeroing coupling terms, strips the acronym and model-suffix decorations from the names, and orders the result by inter-equation dependency.

    Args:
        NMM: The neural-mass model identifier or ontology individual.
        zero_coupling: If true, set coupling symbols to zero in each function.
        **kwargs: Forwarded to `sympify_value` (e.g. `acronym`).

    Returns:
        A dependency-ordered mapping of function names to SymPy expressions.
    """
    func_dict = dict()
    suffix = ontology.get_model_suffix(NMM)
    for k, v in ontology.get_model_functions(NMM).items():
        if v.value == ["numpy.exp"]:
            continue
        symeq = sympify_value(v, **kwargs)

        if not symeq:
            continue
        if zero_coupling:
            symeq = set_specific_symbols_to_zero(symeq)

        k = replace_acronyms(k, v)
        func_dict[k.replace(suffix, "")] = symeq

    func_dict = sort_equations_by_dependencies(func_dict)
    return func_dict


def symbolic_differential_equations(NMM, zero_coupling=False, **kwargs):
    """Return the model's time-derivative equations as SymPy expressions.

    Selects the model derivatives whose name contains `dot`, sympifies each right-hand side, optionally zeroing coupling terms, and strips the model suffix from the keys.

    Args:
        NMM: The neural-mass model identifier or ontology individual.
        zero_coupling: If true, set coupling symbols to zero in each equation.
        **kwargs: Forwarded to `sympify_value` (e.g. `acronym`).

    Returns:
        A mapping of derivative names to SymPy expressions.
    """
    td_dict = dict()
    suffix = ontology.get_model_suffix(NMM)
    for k, v in ontology.get_model_derivatives(NMM).items():
        if "dot" not in k:
            continue
        symeq = sympify_value(v, **kwargs)
        if zero_coupling:
            symeq = set_specific_symbols_to_zero(symeq)
        td_dict[k.replace(suffix, "")] = symeq

    return td_dict


def symbolic_conditions(NMM, zero_coupling=False, **kwargs):
    """Return the model's conditional expressions as SymPy expressions.

    Sympifies each model conditional, optionally zeroing coupling terms, and strips the acronym and model-suffix decorations from the names.

    Args:
        NMM: The neural-mass model identifier or ontology individual.
        zero_coupling: If true, set coupling symbols to zero in each expression.
        **kwargs: Forwarded to `sympify_value` (e.g. `acronym`).

    Returns:
        A mapping of conditional names to SymPy expressions.
    """
    cond_dict = dict()
    suffix = ontology.get_model_suffix(NMM)

    for k, v in ontology.get_model_conditionals(NMM).items():
        symeq = sympify_value(v, **kwargs)
        if zero_coupling:
            symeq = set_specific_symbols_to_zero(symeq)
        k = replace_acronyms(k, v)
        cond_dict[k.replace(suffix, "")] = symeq

    return cond_dict


def symbolic_model_equations(NMM, zero_coupling=False, **kwargs):
    """Return all symbolic equations for a model in one mapping.

    Merges the model's auxiliary functions, time-derivative equations and conditionals into a single dictionary.

    Args:
        NMM: The neural-mass model identifier or ontology individual.
        zero_coupling: If true, set coupling symbols to zero throughout.
        **kwargs: Forwarded to `sympify_value` (e.g. `acronym`).

    Returns:
        A combined mapping of names to SymPy expressions.
    """
    func_dict = symbolic_model_functions(NMM, zero_coupling=zero_coupling, **kwargs)
    td_dict = symbolic_differential_equations(NMM, zero_coupling=zero_coupling, **kwargs)
    cond_dict = symbolic_conditions(NMM, zero_coupling=zero_coupling, **kwargs)
    return {**func_dict, **td_dict, **cond_dict}


def sub_equation(eq, model):
    """Substitute an equation's symbols with their ontology display symbols.

    For each free symbol, looks up the corresponding model variable in the ontology (keeping coupling terms by their bare name) and replaces it with the variable's declared symbol, also applying the canonical coupling and conditional renamings.

    Args:
        eq: The SymPy expression to rewrite.
        model: The model identifier used to resolve variable symbols.

    Returns:
        The expression with symbols substituted for their display symbols.

    Raises:
        ValueError: If a symbol cannot be resolved to a model variable.
    """
    acr = ontology.get_model_acronym(model)
    # Derived from the model so any coupling naming works; the literals are a defensive fallback.
    coupling_keep = set(ontology.get_model_coupling_terms(model).keys()) | {
        "local_coupling",
        "c_pop0",
        "c_pop1",
        "c_pop2",
    }
    sub = {
        "local_coupling": "c_loc",
        "c_pop0": "c_glob0",
        "c_pop1": "c_glob1",
        "lambda": lambda_symbol,
        "short_range": "c_short",
    }
    for s in eq.free_symbols:
        name = s.name + "_" + acr if s.name not in coupling_keep else s.name
        c_rhs = ontology.onto[name]
        if isinstance(c_rhs, type(None)):
            search = ontology.intersection(
                ontology.onto[model].descendants(),
                ontology.onto.search(label=f"{s.name}*"),
            )
            if len(search) == 1:
                c_rhs = search[0]
            else:
                raise ValueError(f"Could not find {eq} in {model}")
        # TODO: duplicated below, could a small method be created instead?
        symb = c_rhs.symbol.first()
        if s.name.endswith("cond"):
            sub.update({s.name: sp.symbols(s.name.replace("cond", "_{cond}"))})

        if symb != s.name and not isinstance(symb, type(None)) and not symb == "":
            sub.update({s.name: sp.symbols(symb.replace(" ", "_"))})
    return eq.subs(sub)


def update_mathematical_relationships(model):
    """Refresh the ontology relationships implied by a model's equations.

    Walks every symbolic equation of the model and, for each free symbol, records the parameter / state-variable / derivative relationship between the symbol's class and the equation's class in the ontology. Equations that are `None` or not valid SymPy expressions are skipped with a message.

    Args:
        model: The model identifier whose relationships are updated.
    """
    for k, v in symbolic_model_equations(model).items():
        k_cls = ontology.find_variables(k, model)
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
            s_cls = ontology.find_variables(symbol.name, model)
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
    with ontology.onto:
        # Append relationships if they don't already exist
        if (
            ontology.onto.Parameter in s_cls.is_a
            or ontology.onto.Function in s_cls.is_a
            or ontology.onto.ConditionalDerivedVariable in s_cls.is_a
        ) and ontology.onto.is_parameter_in.some(k_cls) not in s_cls.is_a:
            s_cls.is_a.append(ontology.onto.is_parameter_in.some(k_cls))

        if ontology.onto.StateVariable in s_cls.is_a and ontology.onto.is_state_variable_of.some(k_cls) not in s_cls.is_a:
            s_cls.is_a.append(ontology.onto.is_state_variable_of.some(k_cls))

        if (
            ontology.onto.TimeDerivative in k_cls.is_a
            # and ontology.onto.has_derivative.some(k_cls) not in s_cls.is_a
        ):
            if s_cls in k_cls.is_a:
                s_cls.is_a.append(ontology.onto.has_derivative.some(k_cls))
                k_cls.is_a.append(ontology.onto.is_derivative_of.some(s_cls))

        # Ensure unique relationships
        s_cls.is_a = list(set(s_cls.is_a))
        k_cls.is_a = list(set(k_cls.is_a))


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
    fpost = ontology.intersection(coupling_function.subclasses(), ontology.onto.Fpost.descendants())
    fpre = ontology.intersection(coupling_function.subclasses(), ontology.onto.Fpre.descendants())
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
        param_props["label"] = ontology.replace_suffix(p.label.first())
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


def get_global_coupling_functions():
    """Return all coupling function classes defined in the ontology.

    Loads the ontology on demand and collects the subclasses of its `Coupling` class.

    Returns:
        A list of the ontology's `Coupling` subclasses.
    """
    onto = ontology.get_onto()
    CouplingFunctions = onto.Coupling.subclasses()

    #     CF.pre = MethodType(get_pre_summation_coupling_function, CF)
    return list(CouplingFunctions)


@functools.cache
def _available_neural_mass_models():
    """The ontology's neural-mass-model classes, resolved and memoised on first use.

    Kept lazy so importing this module (through ``import tvbo``) does not force the ontology to load — it is only needed to validate/build models from the ontology.
    """
    return set(ontology.get_models().values())


def ontology_class(name):
    """The ontology neural mass model labelled *name*, or ``None``.

    Restricted to that branch on purpose: the ontology holds classes of every kind under one label space, and a model must not be filled from a coupling function or an integrator that happens to share its name.
    """
    if not name:
        return None
    found = ontology.onto.search_one(label=str(name))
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
        for k in ontology.get_default_values(ontoclass, class_as_key=True):
            label = ontology.replace_suffix(k.label.first())
            all_names.add(label)
            all_names.update(k.synonym + k.symbol)
        local_dict = {n: Symbol(n) for n in all_names}

        for eq_dict in eq_dicts:
            for item in eq_dict.values():
                if hasattr(item, "equation") and item.equation and hasattr(item.equation, "rhs"):
                    expr = parse_eq(item.equation, local_dict=local_dict)
                    used_symbols.update(str(s) for s in expr.free_symbols)

    for k, v in ontology.get_default_values(ontoclass, class_as_key=True).items():
        label = ontology.replace_suffix(k.label.first())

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


def _fold_range_boundaries(rng, boundaries):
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
    state_variables = ontology.get_model_statevariables(ontoclass)

    functions = order_by_equations(ontology.get_model_functions(ontoclass), dependent_equations)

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
        _sv_domain, _sv_distribution = _fold_range_boundaries(sv_range, boundaries)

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
    onto_coupling_terms = ontology.get_model_coupling_terms(ontoclass, only_global=False)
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

    for condpar in ontology.get_model_conditionals(ontoclass).values():
        name = ontology.replace_suffix(condpar)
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
        ontology.onto.Parameter.descendants(include_self=False),
    )
    for p in parameters:
        pname = ontology.replace_suffix(p)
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
    from tvbo.specify.sources.ontology import update_mathematical_relationships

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


lambda_symbol = sp.symbols("lambda")


def sympify_value(v, acronym="", evaluate=False):
    """Parse a metadata equation's value into a SymPy expression.

    Collects the equation's referenced functions, parameters and state variables as symbols (stripping `acronym` from their labels), normalises NumPy prefixes and coupling terms, adds operator spacing and parses the result.

    Args:
        v: A metadata equation individual exposing `has_function`,
            `has_parameter`, `has_state_variable`, `value` and `label`.
        acronym: Model acronym to strip from the collected symbol names.
        evaluate: Accepted for API symmetry; the expression is always parsed unevaluated.

    Returns:
        The parsed SymPy expression.

    Raises:
        ValueError: If the equation string cannot be parsed.
    """
    eq_parameters = v.has_function + v.has_parameter + v.has_state_variable

    # Create a dictionary of symbols
    symbols_dict = {
        (str(s.label.first().replace(acronym, "")) if s.label.first() else s.name.replace(acronym, "")): Symbol(
            str(s.label.first().replace(acronym, "") if s.label.first() else s.name.replace(acronym, "")),
        )
        for s in eq_parameters
    }
    v = v.value.first()
    v = v.replace("numpy.", "").replace("np.", "") if v else ""
    v = unify_coupling_terms(v)
    eq = add_spaces_around_operators(v)
    scope = ONTOLOGY_SCOPE.extend(symbols_dict)
    # An indexed x_j carries a time dimension the expression does not model
    if "x_j" in eq and "[:" in eq:
        eq = eq.replace("[:,", "[")

    try:
        eq = scope.parse(eq, evaluate=False)
    except Exception as e:
        logger.debug("Error parsing equation %r: %s", eq, e)
        raise ValueError(f"Failed to parse equation: {eq}. Ensure the equation is in a valid format.") from e

    return eq


def set_specific_symbols_to_zero(
    equation,
    symbols_to_zero=coupling_variables,
):
    """Substitute the given symbols with zero in an equation.

    Replaces every symbol named in `symbols_to_zero` with `0`, for example to drop coupling contributions for isolated-node dynamics. A SymPy expression is substituted as it is; a string is parsed in a scope of exactly the names it mentions, so `e`, `I` and `beta` stay the model's symbols rather than sympy's constants.

    Args:
        equation: The SymPy expression, or the equation string, to modify.
        symbols_to_zero: Names of the symbols to set to zero; defaults to the module-level coupling variable names.

    Returns:
        The SymPy expression with the listed symbols replaced by zero.
    """
    if not isinstance(equation, Basic):
        names = set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", str(equation)))
        equation = SymbolContext.auto(names).parse(str(equation), evaluate=False)
    return equation.subs({symbols(name): 0 for name in symbols_to_zero})


ONTOLOGY_SCOPE = BUILTIN_SHADOW.extend(E=IndexedBase("E"), F=IndexedBase("F"))
"""Namespace for equations read out of the OWL ontology.

`E` and `F` are indexed there — an ontology equation writes `E[i]` for a population's
input — so they are bound to `IndexedBase` rather than left to
[`BUILTIN_SHADOW`](../parse/symbols.qmd#BUILTIN_SHADOW), which would make them symbols.
Everything else an ontology equation names is declared per equation by
[`sympify_value`](#tvbo.specify.sources.ontology.sympify_value) from that equation's own
parameters, functions and state variables.
"""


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
