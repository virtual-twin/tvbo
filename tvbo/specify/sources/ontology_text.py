"""Equations, symbols and numbers as the ontology spells them."""

import ast
import logging
import re

import numpy as np
import sympy as sp
from sympy import IndexedBase, Symbol
from sympy.core.basic import Basic
from sympy.core.symbol import symbols

from tvbo.explore.ontology import owl as ontology
from tvbo.explore.ontology.loading import onto
from tvbo.explore.ontology.model_parts import (
    get_model_acronym,
    get_model_conditionals,
    get_model_coupling_terms,
    get_model_derivatives,
    get_model_functions,
    get_model_suffix,
)
from tvbo.specify.equations.dependencies import sort_equations_by_dependencies
from tvbo.specify.equations.symbols import BUILTIN_SHADOW, SymbolContext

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
        list(onto.NeuralMassModel.descendants()),
        list(cls.ancestors()),
    ):
        a = c.acronym.first() if hasattr(c, "acronym") else ""
        if a:
            key = key.replace(f"_{a}", "")
    return key


def _bare_name(name: str, individual, suffix: str) -> str:
    """The name of a model's element without the acronym and the suffix of the model."""
    return replace_acronyms(name, individual).replace(suffix, "")


def symbolic_model_equations(NMM) -> dict:
    """The equations of the neural mass model *NMM*, an identifier or an ontology individual, as SymPy expressions by name: its functions in the order they depend on each other, its time derivatives, whose names end in ``dot``, and its conditionals."""
    suffix = get_model_suffix(NMM)
    functions = {
        _bare_name(name, function, suffix): equation
        for name, function in get_model_functions(NMM).items()
        if function.value != ["numpy.exp"] and (equation := sympify_value(function))
    }
    derivatives = {
        name.replace(suffix, ""): sympify_value(derivative)
        for name, derivative in get_model_derivatives(NMM).items()
        if "dot" in name
    }
    conditions = {
        _bare_name(name, condition, suffix): sympify_value(condition)
        for name, condition in get_model_conditionals(NMM).items()
    }
    return {**sort_equations_by_dependencies(functions), **derivatives, **conditions}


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
    acr = get_model_acronym(model)
    # Derived from the model so any coupling naming works; the literals are a defensive fallback.
    coupling_keep = set(get_model_coupling_terms(model).keys()) | {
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
        c_rhs = onto[name]
        if isinstance(c_rhs, type(None)):
            search = ontology.intersection(
                onto[model].descendants(),
                onto.search(label=f"{s.name}*"),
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
[`sympify_value`](#tvbo.specify.sources.ontology_text.sympify_value) from that equation's own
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
