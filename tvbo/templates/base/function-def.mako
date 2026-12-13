<%doc>
Base Function Definition Template
=================================

Provides reusable defs for generating Python function definitions from TVBO Function objects.
Supports all function types:

1. **Equation-based**: Symbolic expressions parsed with SymPy
2. **Callable-based**: References to external functions with vmap support
3. **Source-code**: Raw Python code (func.source_code or equation.pycode)
4. **Time-range**: Kernel/signal generators over time ranges
5. **Aggregation**: Loss functions with vmap + reduction (for LossFunction)

Usage in other templates:
    <%namespace name="fn" file="/base/function-def.mako"/>
    ${fn.function_def(func, format='jax')}
    ${fn.function_def_with_aggregation(loss_func, format='jax')}

Standalone usage (no model context):
    from tvbo.templates import lookup
    template = lookup.get_template("base/function-def.mako")
    code = template.get_def("function_def").render(func=my_func, format='jax')
</%doc>
<%!
from tvbo.codegen import render_expression, parse_eq
from tvbo.codegen.code import get_printer, render_verbatim
from tvbo.parse.expression import functions_in_scope
from tvbo.templates.base.utils import array_literal, docstring_text, renders_equation

# =============================================================================
# Helper Functions (Python code block - available to all defs)
# =============================================================================

def get_func_args(func):
    """Extract positional argument names (those WITHOUT default values).

    Handles both dict-style (func.arguments.values()) and list-style arguments.
    Only returns arguments that don't have a value set (positional args).
    """
    if not func.arguments:
        return []
    args = func.arguments
    if hasattr(args, 'values'):
        args = args.values()
    # Only include args WITHOUT values (positional args)
    # Args WITH values go in get_func_params_with_defaults
    return [
        arg.name if hasattr(arg, 'name') else str(arg)
        for arg in args
        if not (hasattr(arg, 'value') and arg.value is not None)
    ]


def get_func_params_with_defaults(func):
    """Extract parameters with default values for function signature.

    Returns list of tuples: [(param_name, default_value), ...]
    Includes both argument defaults and equation parameters.
    """
    params = []

    # From arguments
    if func.arguments:
        args = func.arguments.values() if hasattr(func.arguments, 'values') else func.arguments
        for arg in args:
            if hasattr(arg, 'value') and arg.value is not None:
                # Skip pipeline inputs (in1, in2, etc.)
                if arg.name not in ['in1', 'in2', 'in3', 'x', 'y']:
                    value = arg.value
                    # Quote string values that aren't numbers
                    if isinstance(value, str) and not value.replace('.','').replace('-','').replace('e','').isdigit():
                        value = f"'{value}'"
                    params.append((arg.name, value))

    # From equation parameters
    if func.equation and hasattr(func.equation, 'parameters') and func.equation.parameters:
        for name, param in func.equation.parameters.items():
            if hasattr(param, 'value') and param.value is not None:
                params.append((name, param.value))

    return params


def array_defaults(params, format):
    """*params* with each default :func:`array_literal` prints as an array of *format*'s array module printed so, since an equation computes on its arguments as arrays; any other default as given."""
    module = getattr(get_printer(format), '_module', '')
    return [(name, array_literal(value, module) or value) for name, value in params]


def get_equation_rhs(func):
    """Get the equation RHS string from a Function object."""
    if func.equation:
        if hasattr(func.equation, 'rhs') and func.equation.rhs:
            return func.equation.rhs
        # Direct string equation
        if isinstance(func.equation, str):
            return func.equation
    return None


from tvbo.templates.base.utils import get_source_code


def get_enum_text(enum_val):
    """Extract text value from enum (handles both PermissibleValue and string)."""
    if enum_val is None:
        return None
    if hasattr(enum_val, 'text'):
        return enum_val.text
    return str(enum_val).split('.')[-1]  # Handle 'DimensionType.node' -> 'node'


def render_body(func, format='jax', user_functions=None, render_func=None):
    """Render the function body expression.

    Parameters
    ----------
    func : Function
        The function object
    format : str
        Output format ('jax', 'numpy', 'python')
    user_functions : dict, optional
        Custom function mappings for the printer
    render_func : callable, optional
        Custom render function (e.g., model.render_equation)
    """
    # Use custom render function if provided (for model context)
    if render_func is not None:
        return render_func(func)

    # Get equation RHS
    rhs = get_equation_rhs(func)
    if rhs is None:
        raise ValueError(f"Function {func.name} has no equation.rhs")

    # Check for raw Python code patterns (array slicing, etc.)
    if '[' in rhs and ('::' in rhs or ':' in rhs):
        # Likely raw Python slicing - use as-is
        return rhs

    # Parse and render symbolic expression
    return render_expression(rhs, format=format, user_functions=user_functions or {})
%>

## =============================================================================
## Main Function Definition Defs
## =============================================================================

<%def name="function_signature(func, extra_args=None, params_with_defaults=None)">
<%
    """Generate function signature: def name(args, params=defaults)"""
    args = get_func_args(func)
    if extra_args:
        args = list(extra_args) + args

    params = params_with_defaults or get_func_params_with_defaults(func)
    param_strs = [f"{name}={value}" for name, value in params]

    all_args = args + param_strs
    signature = ', '.join(all_args)
%>\
def ${func.name}(${signature}):\
</%def>

<%def name="function_def(func, format='jax', user_functions=None, render_func=None, render_func_cse=None, docstring=None, laid_axes=None)">
<%
    """Generate a complete function definition.

    Handles all function types:
    - source_code: Raw Python code
    - time_range: Kernel generators with time array
    - callable: External function wrappers with apply_on_dimension support
    - equation: Symbolic expression

    *laid_axes*, the axes each symbol of an equation body carries, lays the operands of each elementwise combination in the body on one set of axes by name (:func:`tvbo.codegen.dims.broadcast_by_name`).
    """
    # Determine function type and generate body
    source = get_source_code(func)
    rhs = get_equation_rhs(func)
    has_callable = hasattr(func, 'callable') and func.callable is not None
    has_time_range = hasattr(func, 'time_range') and func.time_range

    # Build docstring
    doc = docstring or (func.description if hasattr(func, 'description') and func.description else None)
    doc = docstring_text(doc) if doc else None

    args = get_func_args(func)
    params = get_func_params_with_defaults(func)
    equation_body = renders_equation(func)
    if equation_body:
        params = array_defaults(params, format)
    param_strs = [f"{name}={value}" for name, value in params]
    all_args = args + param_strs
    signature = ', '.join(all_args)

    # Collect all parameter names for expression rendering
    all_param_names = args + [name for name, _ in params]

    # Handle callable-based functions
    callable_ref = None
    callable_name = None
    apply_on_node = False
    is_simple_callable = False  # No wrapper needed, just import
    if has_callable:
        c = func.callable
        module = getattr(c, 'module', None)
        callable_name = getattr(c, 'name', None) or getattr(c, 'qualname', None)
        # Use _callable_{name} as reference (assumes import generated elsewhere)
        if module and callable_name:
            callable_ref = f"_callable_{callable_name}"
        elif callable_name:
            callable_ref = callable_name
        # Check apply_on_dimension
        apply_dim = get_enum_text(getattr(func, 'apply_on_dimension', None))
        apply_on_node = apply_dim == 'node'
        # Check if simple callable (no wrapper needed): no args with defaults, no apply_on_dimension, name matches
        if not apply_on_node and not params and str(func.name) == callable_name:
            is_simple_callable = True

    # Compute body for equation-based functions. When a CSE renderer is provided
    # (interpreted backends), hoist repeated subexpressions — including repeated
    # model-function calls — into locals so each is evaluated once; otherwise emit a
    # single flat return expression (jax leans on XLA's JIT-time CSE instead).
    body = None
    cse_setup = None
    cse_final = None
    if equation_body:
        is_slicing = '[' in rhs and ('::' in rhs or ':' in rhs)
        if render_func_cse is not None and not is_slicing:
            cse_setup, cse_final = render_func_cse(func)
        elif render_func is not None:
            body = render_func(func)
        elif is_slicing:
            body = rhs  # raw Python slicing - use as-is
        else:
            body = render_expression(rhs, format=format, user_functions=functions_in_scope(rhs, user_functions, all_param_names), parameters=all_param_names, laid_axes=laid_axes)
%>\
% if source:
## Source code function - use raw code
def ${func.name}(${signature}):
% if doc:
    """${doc}"""
% endif
    return ${source | trim}
% elif has_time_range:
## Time-range kernel generator
${time_range_function(func, format=format)}
% elif has_callable and callable_ref:
## Callable-based function
% if is_simple_callable:
## Simple callable - no wrapper needed (just use import)
## SKIP: ${func.name} = ${callable_ref} (import handles this)
% elif apply_on_node and args:
def ${func.name}(${signature}):
% if doc:
    """${doc}

    Applied per-node via vmap (axis=1 in, axis=1 out).
    """
% endif
    return jax.vmap(lambda x: ${callable_ref}(x, ${', '.join([f'{n}={n}' for n in [name for name, _ in params]])}), in_axes=1, out_axes=1)(${args[0]})
% else:
def ${func.name}(${signature}):
% if doc:
    """${doc}"""
% endif
    return ${callable_ref}(${', '.join(all_args)})
% endif
% elif rhs:
## Equation-based function
def ${func.name}(${signature}):
% if doc:
    """${doc}"""
% endif
% if cse_setup is not None:
% for _cse_name, _cse_expr in cse_setup:
    ${_cse_name} = ${_cse_expr}
% endfor
    return ${cse_final}
% else:
    return ${body}
% endif
% else:
## Fallback - empty function
def ${func.name}(${signature}):
% if doc:
    """${doc}"""
% endif
    pass
% endif
</%def>

<%def name="time_range_function(func, format='jax', simple=None)">
<%
    """Generate a time-range based kernel/signal generator function.
    
    Parameters
    ----------
    simple : bool, optional
        If True, return just array (for tvboptim). If None, auto-detect from arguments.
        If function has 'duration' and 'dt' arguments (no 'ts'), use simple mode.
    
    Time generation:
    - If time_range.n is set: use linspace(lo, hi, n) for exact sample count; an expression `n` is computed from the function's arguments when it is called
    - If time_range.step is set: use arange(lo, hi, step) for exact step size

    The body is printed in its authored operation order where the format allows (render_verbatim), so a kernel written as its reference computes it is reproduced bit for bit.
    """
    lo = func.time_range.lo if func.time_range.lo else 0
    hi = func.time_range.hi
    step = func.time_range.step if hasattr(func.time_range, 'step') and func.time_range.step else None
    n_samples = func.time_range.n if hasattr(func.time_range, 'n') and func.time_range.n else None
    if isinstance(n_samples, str) and not n_samples.strip().isdigit():
        n_samples = render_verbatim(n_samples, format='python') or n_samples

    # Determine time generation method
    use_linspace = n_samples is not None
    if not use_linspace and step is None:
        step = 'dt'  # Default to dt if neither specified

    # Get function arguments
    args = get_func_args(func)
    params = get_func_params_with_defaults(func)
    param_strs = [f"{name}={value}" for name, value in params]

    # Auto-detect simple mode: if 'duration' and 'dt' are args, use simple output
    if simple is None:
        arg_names = set(args + [n for n, _ in params])
        simple = ('duration' in arg_names or 'dt' in arg_names) and 'ts' not in arg_names

    # Render the equation body with 't' as a known parameter
    rhs = get_equation_rhs(func)
    eq_param_names = []
    if func.equation and hasattr(func.equation, 'parameters') and func.equation.parameters:
        eq_param_names = list(func.equation.parameters.keys())
    all_params = ['t'] + eq_param_names + args + [n for n, _ in params]
    body = (render_verbatim(rhs, format=format) or render_expression(rhs, format=format, parameters=all_params)) if rhs else '0.0'

    np_module = 'jnp' if format == 'jax' else 'np'

    # Build signature
    if simple:
        signature = ', '.join(args + param_strs)
    else:
        signature = ', '.join(['ts'] + args + param_strs)
        if step:
            step = step.replace('input.', 'ts.') if isinstance(step, str) else step
%>\
def ${func.name}(${signature}):
% if hasattr(func, 'description') and func.description:
    """${docstring_text(func.description)}"""
% endif
% if use_linspace:
    t = ${np_module}.linspace(${lo}, ${hi}, ${n_samples})
% else:
    t = ${np_module}.arange(${lo}, ${hi}, ${step})
% endif
% if simple:
    return ${body}
% else:
    data = ${body}
    return ts.duplicate(time=t, data=data, title='${func.name}')
% endif
</%def>

<%def name="callable_function(func, format='jax', callable_ref=None)">
<%
    """Generate a callable-based function with vmap support.

    Handles external function calls with proper array dimension mapping.
    """
    if not func.callable:
        raise ValueError(f"Function {func.name} has no callable")

    ref = callable_ref or f"_jax_{func.callable.name}"

    # Collect parameters
    params = get_func_params_with_defaults(func)
    param_strs = [f"{name}={value}" for name, value in params]

    # Determine TimeSeries inputs (in1, in2, etc.)
    ts_args = []
    if func.arguments:
        args = func.arguments.values() if hasattr(func.arguments, 'values') else func.arguments
        for arg in args:
            if arg.name in ['in1', 'in2', 'in3']:
                ts_args.append(arg.name)

    # Build signature
    sig_parts = ['signal_ts']
    sig_parts.extend(ts_args)
    if param_strs:
        sig_parts.extend(param_strs)
    signature = ', '.join(sig_parts)

    # Build kwargs for lambda
    call_kwargs = ', '.join([f'{name}={name}' for name, _ in params]) if params else ''

    np_module = 'jnp' if format == 'jax' else 'np'
%>\
def ${func.name}(${signature}):
% if hasattr(func, 'description') and func.description:
    """${docstring_text(func.description)}"""
% endif
% if ts_args:
    # Secondary inputs (e.g., kernels) - extract 1D data
    kernel_data = ${ts_args[0]}.data.squeeze()  # Assume 1D kernel
    # Apply callable with vmap over spatial dimensions only (nodes, state_vars, samples)
    _apply_1d = lambda x: ${ref}(x, kernel_data${', ' + call_kwargs if call_kwargs else ''})
    _apply_nodes = lambda x: jax.vmap(_apply_1d, in_axes=1, out_axes=1)(x)
    _apply_svars = lambda x: jax.vmap(_apply_nodes, in_axes=1, out_axes=1)(x)
    data = jax.vmap(_apply_svars, in_axes=3, out_axes=3)(signal_ts.data)
% else:
    # Apply callable with vmap over all dimensions
    _apply_1d = lambda x: ${ref}(x${', ' + call_kwargs if call_kwargs else ''})
    _apply_nodes = lambda x: jax.vmap(_apply_1d, in_axes=1, out_axes=1)(x)
    _apply_svars = lambda x: jax.vmap(_apply_nodes, in_axes=1, out_axes=1)(x)
    data = jax.vmap(_apply_svars, in_axes=3, out_axes=3)(signal_ts.data)
% endif

    # Time axis: preserve if same length, otherwise reconstruct
    time = signal_ts.time if data.shape[0] == len(signal_ts.time) else ${np_module}.arange(data.shape[0]) * signal_ts.sample_period
    return signal_ts.duplicate(time=time, data=data, title='${func.name}')
</%def>

## =============================================================================
## Aggregation Support (for LossFunction)
## =============================================================================

<%def name="function_def_with_aggregation(func, format='jax', user_functions=None, inner_func_names=None)">
<%
    """Generate a loss function with aggregation (vmap + reduction).

    Supports:
    - SymPy indexed notation: Sum(f(x[i], y[i]), (i, 0, n-1))
    - Metadata aggregation: aggregate.over + aggregate.type

    Parameters
    ----------
    func : LossFunction
        The loss function with optional aggregate specification
    format : str
        Output format ('jax', 'numpy')
    user_functions : dict, optional
        Custom function mappings (e.g., {'correlation': 'correlation'})
    inner_func_names : list, optional
        Names of inner functions that should be recognized (not implicit multiplication)
    """
    # Get aggregation spec
    has_aggregate = hasattr(func, 'aggregate') and func.aggregate is not None

    if has_aggregate:
        agg_over = get_enum_text(func.aggregate.over)
        agg_type = get_enum_text(func.aggregate.type)
    else:
        agg_over = None
        agg_type = 'none'

    # Build user_functions dict including inner functions
    uf = dict(user_functions or {})
    if inner_func_names:
        for name in inner_func_names:
            if name not in uf:
                uf[name] = name

    # Render the per-element loss expression
    rhs = get_equation_rhs(func)
    if rhs is None:
        raise ValueError(f"LossFunction {func.name} has no equation.rhs")

    # Parse to check for indexed aggregation and extract free symbols
    from tvbo.parse.expression import parse_eq, Mean
    from sympy import Sum, Product, Symbol

    parsed = parse_eq(rhs, functions=list(uf.keys()))

    # Collect arguments - prefer explicit args, fallback to equation free symbols
    args = get_func_args(func)
    if not args:
        # Infer arguments from free symbols in the equation (excluding known functions)
        known_funcs = set(uf.keys()) | {'Sum', 'Mean', 'Product', 'sqrt', 'exp', 'log', 'abs', 'mean', 'std', 'var'}
        if hasattr(parsed, 'free_symbols'):
            inferred_args = sorted([str(s) for s in parsed.free_symbols if str(s) not in known_funcs])
            args = inferred_args

    params = get_func_params_with_defaults(func)
    param_strs = [f"{name}={value}" for name, value in params]
    all_args = args + param_strs
    signature = ', '.join(all_args) if all_args else '*args'

    # For vmap call, use args or *args depending on what we have
    inner_args = ', '.join(args) if args else '*args'
    uses_varargs = not args

    # Check if expression contains indexed aggregation (Sum, Mean, Product with limits)
    has_indexed_agg = any(
        isinstance(sub, (Sum, Product, Mean)) and hasattr(sub, 'limits') and sub.limits
        for sub in parsed.atoms() | {parsed}
    ) if hasattr(parsed, 'atoms') else False

    # Render body
    body = render_expression(parsed, format=format, user_functions=uf)

    np_module = 'jnp' if format == 'jax' else 'np'

    # Map dimension to axis
    dim_to_axis = {
        'time': 0,
        'node': 0,  # Assuming node is first dimension after vmap
        'region': 0,
        'state': 1,
        'mode': 2,
        'sample': -1,
    }

    # Reduction function mapping
    reduction_map = {
        'mean': f'{np_module}.mean',
        'sum': f'{np_module}.sum',
        'max': f'{np_module}.max',
        'min': f'{np_module}.min',
        'none': None,
    }
%>\
def ${func.name}(${signature}):
% if hasattr(func, 'description') and func.description:
    """${docstring_text(func.description)}"""
% endif
% if has_indexed_agg:
    ## Expression already contains Sum/Mean with indices - printer handles it
    return ${body}
% elif has_aggregate and agg_type != 'none':
    ## Metadata-driven aggregation with vmap + reduction
% if uses_varargs:
    def _per_element_loss(*args):
        return ${body}

    # vmap over ${agg_over} dimension, then reduce with ${agg_type}
    per_element_losses = jax.vmap(_per_element_loss)(*args)
% else:
    def _per_element_loss(${inner_args}):
        return ${body}

    # vmap over ${agg_over} dimension, then reduce with ${agg_type}
    per_element_losses = jax.vmap(_per_element_loss)(${inner_args})
% endif
    return ${reduction_map[agg_type]}(per_element_losses)
% else:
    ## No aggregation - direct evaluation
    return ${body}
% endif
</%def>

## =============================================================================
## Indexed Mathematical Functions (Sum, Mean, Product)
## =============================================================================

<%def name="indexed_function(func, format='jax', user_functions=None)">
<%
    """Generate a function with proper indexed aggregation handling.

    This def properly handles mathematical notation like:
    - Sum(x[i] * y[i], (i, 0, n-1)) -> jnp.sum(x * y)
    - Mean((x[i] - mean(x))**2, (i, 0, n-1)) -> jnp.mean((x - jnp.mean(x))**2)
    - Sum((x[i] - mean(x)) * (y[i] - mean(y)), (i, 0, n-1)) / sqrt(...)

    The printers in tvbo.codegen.code handle the translation.
    """
    args = get_func_args(func)
    params = get_func_params_with_defaults(func)
    param_strs = [f"{name}={value}" for name, value in params]
    all_args = args + param_strs
    signature = ', '.join(all_args)

    rhs = get_equation_rhs(func)
    body = render_expression(rhs, format=format, user_functions=user_functions or {})
%>\
def ${func.name}(${signature}):
% if hasattr(func, 'description') and func.description:
    """${docstring_text(func.description)}"""
% endif
    return ${body}
</%def>

## =============================================================================
## Utility Defs
## =============================================================================

<%def name="function_body_only(func, format='jax', user_functions=None, render_func=None)">
<%
    """Render just the function body (return expression), no def statement."""
    rhs = get_equation_rhs(func)
    if render_func is not None:
        body = render_func(func)
    elif rhs and '[' in rhs and ('::' in rhs or ':' in rhs):
        body = rhs
    elif rhs:
        body = render_expression(rhs, format=format, user_functions=user_functions or {})
    else:
        body = 'None'
%>\
${body}\
</%def>

<%def name="inline_function(func, format='jax', user_functions=None)">
<%
    """Generate a lambda expression for the function."""
    args = get_func_args(func)
    rhs = get_equation_rhs(func)
    if rhs and '[' in rhs and ('::' in rhs or ':' in rhs):
        body = rhs
    elif rhs:
        body = render_expression(rhs, format=format, user_functions=user_functions or {})
    else:
        body = 'None'
    arg_str = ', '.join(args)
%>\
lambda ${arg_str}: ${body}\
</%def>
