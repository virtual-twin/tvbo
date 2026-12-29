"""A Python expression written in another language node by node, as it was written, without computing with it."""

import ast
import re

from sympy import Symbol

from tvbo.generate.printing.array_names import ARRAY_FUNCTION_MAPPINGS
from tvbo.generate.printing.code import render_expression
from tvbo.specify.elaboration.axis_calls import NAME_ARGUMENTS
from tvbo.specify.elaboration.axis_rules import is_static
from tvbo.specify.equations.expression import parse_eq

_VERBATIM_FORMATS = frozenset({"jax", "numpy", "python"})


_VERBATIM_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.FloorDiv,
    ast.USub,
    ast.UAdd,
    ast.Gt,
    ast.Lt,
    ast.GtE,
    ast.LtE,
    ast.Eq,
    ast.NotEq,
)


_VERBATIM_CONSTANTS = frozenset({"pi"})


_VERBATIM_BUILTINS = frozenset({"int", "float"})


_STATIC_CALLS = frozenset({"Min", "Max", "floor"})
"""The calls that print as Python arithmetic over a value known when the code is generated (:func:`tvbo.specify.elaboration.axis_rules.is_static`)."""


_ATOMIC = (ast.Call, ast.Subscript, ast.Attribute, ast.Name, ast.Constant)


def _verbatim_tree(source):
    """*source* parsed as Python syntax, or ``None`` when it is more than arithmetic, comparisons and positional calls over names and numbers (a subscript, a ``^``, a keyword argument, …)."""
    if "^" in str(source):
        return None
    try:
        tree = ast.parse(str(source).strip(), mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, _VERBATIM_NODES) or (
            isinstance(node, ast.Call) and (node.keywords or not isinstance(node.func, ast.Name))
        ):
            return None
    return tree


def _is_int_literal(node):
    """Whether *node* is an integer literal, negated or not: an argument a primitive may read as a literal (an axis), which has no operation order to keep."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and type(node.value) is int


def _is_name_argument(node, callee, position):
    """Whether *node*, argument *position* of *callee*, is a string where *callee* takes a name fixed when the code is generated (:data:`tvbo.specify.elaboration.axis_calls.NAME_ARGUMENTS`), which the printer reads rather than passes on."""
    return isinstance(node, ast.Constant) and type(node.value) is str and NAME_ARGUMENTS.get(callee) == position


def _as_node(text):
    """*text* as a node ``ast.unparse`` writes verbatim, parenthesised unless it is already atomic."""
    atomic = isinstance(ast.parse(text, mode="eval").body, _ATOMIC)
    return ast.Name(id=text if atomic else f"({text})", ctx=ast.Load())


class _Bind(ast.NodeTransformer):
    """Replaces each free name in *bindings* with its value: a number as its literal, a negative one as the negation of its magnitude so it keeps its sign under an operator that binds tighter (``k ** 2``), a string as the local it is emitted as. A callee is never a free name."""

    def __init__(self, tree, bindings):
        self.callees = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
        self.bindings = bindings

    def visit_Name(self, node):
        if id(node) in self.callees or node.id not in self.bindings:
            return node
        value = self.bindings[node.id]
        if isinstance(value, str):
            return _as_node(value)
        if isinstance(value, (int, float)) and str(value).startswith("-"):
            return ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=-value))
        return ast.Constant(value=value)


def bind_names(source, bindings):
    """*source* with the free names in *bindings* bound, and the names left free, as ``(text, free)``.

    The operation order is kept exactly as written, which is what :func:`render_verbatim` prints. ``None`` when *source* is not plain Python arithmetic (see :func:`render_verbatim`).
    """
    tree = _verbatim_tree(source)
    if tree is None:
        return None
    tree = _Bind(tree, dict(bindings)).visit(tree)
    callees = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    free = {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and id(node) not in callees and node.id.isidentifier()
    }
    return ast.unparse(tree.body), free - _VERBATIM_CONSTANTS


def render_verbatim(source, format="jax", user_functions=None, bindings=None):
    """*source*, a Python-syntax expression, printed for *format* in its authored operation order.

    SymPy canonicalises a product even when it parses unevaluated (``(t / 1000.0) / tau`` becomes ``t/(1000.0*tau)``, ``k / m`` becomes ``k*m**(-1.0)``, ``k_1 * V_0`` becomes ``V_0*k_1``), and floating-point arithmetic is not associative, so a reference implementation is matched bit for bit only by keeping every operator, grouping and literal as written. The expression is walked as Python syntax instead. Each call is spelled as :func:`render_expression` spells that function for *format*, with its arguments printed the same way, so the backend's vocabulary (``jnp.exp``, the array primitives, …) stays the printer's; ``pi`` is spelled by the printer too, Python's ``int`` and ``float`` are called as written, and every other name is printed as written unless *bindings* binds it (see :func:`bind_names`).

    Returns ``None`` when *format* is not Python-family or *source* is more than arithmetic, comparisons and positional calls over names and numbers (a subscript, a ``^``, a keyword argument, …), for the caller to fall back to :func:`render_expression`.
    """
    tree = _verbatim_tree(source) if format in _VERBATIM_FORMATS else None
    if tree is None:
        return None
    tree = _Bind(tree, dict(bindings or {})).visit(tree)
    callees = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}

    class _Spell(ast.NodeTransformer):
        def visit_Name(self, node):
            if id(node) not in callees and node.id in _VERBATIM_CONSTANTS:
                return _as_node(render_expression(node.id, format=format))
            return node

        def visit_Call(self, node):
            if node.func.id in _STATIC_CALLS:
                names = sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name) and id(n) not in callees})
                whole = parse_eq(ast.unparse(node), parameters=names, functions=[*ARRAY_FUNCTION_MAPPINGS.get(format, {})])
                if is_static(whole):
                    return _as_node(render_expression(whole, format=format, parameters=names))
            visited = [self.visit(arg) for arg in node.args]
            args = [ast.unparse(arg) for arg in visited]
            if node.func.id in _VERBATIM_BUILTINS:
                return _as_node(f"{node.func.id}({', '.join(args)})")
            slots = [
                text if _is_int_literal(arg) or _is_name_argument(arg, node.func.id, i) else f"__verbatim_{i}__"
                for i, (arg, text) in enumerate(zip(visited, args, strict=True))
            ]
            holders = [slot for slot in slots if slot.startswith("__verbatim_")]
            known = [*(user_functions or {}), *ARRAY_FUNCTION_MAPPINGS.get(format, {})]
            call = parse_eq(f"{node.func.id}({', '.join(slots)})", parameters=holders, functions=known)
            if Symbol(node.func.id) in call.free_symbols:
                raise ValueError(f"{node.func.id!r} in {str(source)!r} is not a function the {format} printer knows.")
            text = render_expression(call, format=format, user_functions=user_functions, parameters=holders)

            def argument(m):
                """The argument a placeholder stands for, parenthesised unless it is atomic or a whole call argument."""
                arg = args[int(m.group(2))]
                whole = m.group(1) in ("(", ", ") and m.group(3) in (")", ",")
                return (
                    m.group(1)
                    + (arg if whole or isinstance(ast.parse(arg, mode="eval").body, _ATOMIC) else f"({arg})")
                    + m.group(3)
                )

            return _as_node(re.sub(r"(\(|, |)__verbatim_(\d+)__(\)|,|)", argument, text))

    return ast.unparse(_Spell().visit(tree).body)
