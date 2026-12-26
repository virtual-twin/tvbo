"""What each library calls the array functions an equation uses."""


def _qualify(module, names):
    """Prefix a SymPy name table with a printer's module, or leave it bare without one.

    An empty module is how a printer says its target resolves the array vocabulary itself — see [`_ArrayFunctionPrinterMixin._afn`](#_ArrayFunctionPrinterMixin).
    """
    prefix = f"{module}." if module else ""
    return {name: prefix + target for name, target in names.items()}


_MODULE_ARRAY_FUNCTIONS = {
    name: name
    for name in (
        # reductions
        "sum",
        "mean",
        "std",
        "var",
        "max",
        "min",
        "abs",
        "prod",
        "cumsum",
        # shape / construction / manipulation
        "concatenate",
        "stack",
        "vstack",
        "hstack",
        "pad",
        "roll",
        "flip",
        "reshape",
        "transpose",
        "expand_dims",
        "take",
        "tile",
        "repeat",
        "arange",
        "zeros",
        "ones",
        "clip",
        "interp",
        "any",
        "all",
        "dot",
        "matmul",
        # element-wise
        "round",
        "log10",
    )
}
"""The array vocabulary NumPy and JAX both spell as the module function of the same name, unqualified; each printer prefixes it with its own module through `_qualify`."""


# The ARRAY_FUNCTIONS of `tvbo.specify.equations.expression` to their per-format implementations, consumed through `known_functions`.
ARRAY_FUNCTION_MAPPINGS = {
    "jax": _qualify("jnp", _MODULE_ARRAY_FUNCTIONS),
    "numpy": _qualify("np", _MODULE_ARRAY_FUNCTIONS),
    "julia": {
        "sum": "sum",
        "mean": "mean",
        "std": "std",
        "var": "var",
        "max": "maximum",
        "min": "minimum",
        "abs": "abs",
        "prod": "prod",
        "cumsum": "cumsum",
        "diff": "diff",
        "argmax": "argmax",
        "argmin": "argmin",
        "concatenate": "vcat",
        "stack": "stack",
        "vstack": "vcat",
        "hstack": "hcat",
        "flip": "reverse",
        "reshape": "reshape",
        "transpose": "transpose",
        "clip": "clamp",
        "dot": "dot",
        "matmul": "*",
    },
    "python": {
        "sum": "sum",
        "mean": "statistics.mean",
        "std": "statistics.stdev",
        "var": "statistics.variance",
        "max": "max",
        "min": "min",
        "abs": "abs",
        "prod": "math.prod",
        "concatenate": "list.__add__",
    },
}
