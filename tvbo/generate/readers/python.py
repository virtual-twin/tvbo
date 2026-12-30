"""Reads the derivatives a generated Python model states, with Python's own `ast`."""

from __future__ import annotations

import ast
import operator
from itertools import pairwise

import sympy as sp

from tvbo.generate.readers.expressions import (
    FUNCTIONS,
    MODES_FLATTENED,
    SHAPE_ONLY,
    STACKING,
    UNARY,
    LocalValue,
    ModelInput,
    Readback,
    ReadingScope,
    Unreadable,
    apply_function,
    piecewise_of,
)
from tvbo.specify.equations.text import sympify

PYTHON_CONSTANTS = {"pi": sp.pi, "inf": sp.oo, "e": sp.E}
"""The constants of a numeric module, read where the code names them as attributes (`np.pi`, `jnp.e`)."""


_DFUN = ("dfun", {"current_state": "state", "cX": "rows", "_p": "named"})


PYTHON_ENTRY = {
    "jax": _DFUN,
    "numpy": _DFUN,
    "tvb": ("dfun", {"self": "named", "state_variables": "state", "coupling": "rows"}),
    "tvboptim": ("dynamics", {"self": "named", "state": "state", "params": "named", "coupling": "named", "external": "named"}),
}
"""The function each Python format puts its derivatives in, and how each of its arguments is read: by position (``state``), by the row of the coupling's output each input reads (``rows``), or by attribute name."""


_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: sp.Mod,
}


_COMPARE = {ast.Lt: sp.Lt, ast.LtE: sp.Le, ast.Gt: sp.Gt, ast.GtE: sp.Ge, ast.Eq: sp.Eq, ast.NotEq: sp.Ne}


_PYTHON_UNARY = {ast.USub: UNARY["-"], ast.UAdd: UNARY["+"], ast.Not: UNARY["!"], ast.Invert: UNARY["!"]}


def dotted(node) -> str:
    """`jnp.special.erfc` for the attribute chain that spells it, or `""` for anything else."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else ""


class PythonReader:
    """Interprets a Python expression tree over an environment of SymPy values."""

    def __init__(self, scope: ReadingScope, environment: dict | None = None, modules: frozenset = frozenset()):
        self.scope = scope
        self.environment = dict(environment or {})
        self.modules = modules
        self.pinned: dict = {}

    def run(self, statements):
        """Execute straight-line *statements* and return what they return."""
        for statement in statements:
            if isinstance(statement, ast.Return):
                return self.value(statement.value)
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
                continue
            if isinstance(statement, ast.Assign):
                first = statement.targets[0]
                direct = (
                    len(statement.targets) == 1 and isinstance(first, ast.Name) and isinstance(statement.value, ast.Subscript)
                )
                value = self.subscript(statement.value, bound=first.id) if direct else self.value(statement.value)
                for target in statement.targets:
                    self.assign(target, value)
                continue
            if isinstance(statement, ast.FunctionDef):
                self.environment[statement.name] = LocalValue(
                    [argument.arg for argument in statement.args.args], statement.body
                )
                continue
            if isinstance(statement, ast.If) and self.binds_nothing(statement):
                continue
            raise Unreadable(f"line {statement.lineno}: a {type(statement).__name__} statement")
        raise Unreadable("the entry point returns nothing")

    @staticmethod
    def binds_nothing(conditional: ast.If) -> bool:
        """Whether a conditional only stores attributes on the instance, which no derivative is read from."""
        return all(
            isinstance(statement, ast.Assign)
            and all(isinstance(target, ast.Attribute) and dotted(target).startswith("self.") for target in statement.targets)
            for statement in [*conditional.body, *conditional.orelse]
        )

    def assign(self, target, value) -> None:
        """Bind the *value* an assignment gives to its *target*: a name, a tuple of names, or an entry of an array."""
        if isinstance(target, ast.Name):
            self.environment[target.id] = value
            self.scope.pin(self.pinned, target.id, value)
        elif isinstance(target, ast.Tuple) and isinstance(value, tuple) and len(target.elts) == len(value):
            for element, item in zip(target.elts, value, strict=True):
                self.assign(element, item)
        elif not (isinstance(target, ast.Attribute) and dotted(target) == f"self.{target.attr}"):
            raise Unreadable(f"line {target.lineno}: an assignment to {ast.unparse(target)}")

    def value(self, node):  # noqa: C901 — one branch per expression node kind
        """What the expression *node* stands for: a SymPy expression, or a list of them for an array."""
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else sympify(node.value)
        if isinstance(node, ast.Name):
            if node.id not in self.environment:
                raise Unreadable(f"line {node.lineno}: `{node.id}` is read before anything binds it")
            return self.environment[node.id]
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(self.value(element) for element in node.elts)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](self.value(node.left), self.value(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _PYTHON_UNARY:
            return _PYTHON_UNARY[type(node.op)](self.value(node.operand))
        if isinstance(node, ast.BoolOp):
            return (sp.And if isinstance(node.op, ast.And) else sp.Or)(*[self.value(v) for v in node.values])
        if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
            operands = [self.value(node.left), *[self.value(c) for c in node.comparators]]
            return sp.And(*[_COMPARE[type(op)](a, b) for op, (a, b) in zip(node.ops, pairwise(operands), strict=True)])
        if isinstance(node, ast.IfExp):
            condition = self.value(node.test)
            if condition is True or condition is False:
                return self.value(node.body if condition else node.orelse)
            return piecewise_of(condition, self.value(node.body), self.value(node.orelse))
        if isinstance(node, ast.Attribute):
            return self.attribute(node)
        if isinstance(node, ast.Subscript):
            return self.subscript(node)
        if isinstance(node, ast.Call):
            return self.call(node)
        raise Unreadable(f"line {node.lineno}: the expression {ast.unparse(node)}")

    def attribute(self, node):
        """What a dotted name stands for: a constant of an array module, or an input the model reads by name."""
        module, _, name = dotted(node).rpartition(".")
        if module.split(".")[0] in self.modules:
            if name in PYTHON_CONSTANTS:
                return PYTHON_CONSTANTS[name]
            raise Unreadable(f"line {node.lineno}: the constant {ast.unparse(node)}")
        if node.attr == "shape":
            return None
        base = self.value(node.value)
        if isinstance(base, ModelInput) and base.role == "named":
            return self.scope.symbol(node.attr)
        raise Unreadable(f"line {node.lineno}: the attribute {ast.unparse(node)}")

    def subscript(self, node, bound: str | None = None):
        """What the subscript *node* reads; *bound* is the name it is assigned to where it is a whole right-hand side."""
        base = self.value(node.value)
        index = node.slice.elts[0] if isinstance(node.slice, ast.Tuple) else node.slice
        if not (isinstance(index, ast.Constant) and isinstance(index.value, int)):
            raise Unreadable(f"line {node.lineno}: the index in {ast.unparse(node)}")
        if isinstance(base, ModelInput) and base.role == "state":
            return self.scope.state(index.value)
        if isinstance(base, ModelInput) and base.role == "rows":
            return self.scope.row(index.value, bound)
        if isinstance(node.value, ast.Call) and dotted(node.value.func).endswith("atleast_1d") and index.value == 0:
            return base
        raise Unreadable(f"line {node.lineno}: the subscript {ast.unparse(node)}")

    def call(self, node):
        """The expression a function call stands for: a mathematical function, or a local one with its arguments bound."""
        spelled = dotted(node.func)
        if isinstance(node.func, ast.Attribute) and spelled.split(".")[0] not in self.modules:
            raise Unreadable(f"line {node.lineno}: the method call {ast.unparse(node)}")
        name = next((spelling for spelling in FUNCTIONS if spelled.endswith(f".{spelling}")), spelled.rpartition(".")[2])
        if name == "hasattr":
            return True
        arguments = [self.value(argument) for argument in node.args]
        keywords = {keyword.arg: _literal(keyword) for keyword in node.keywords}
        local = self.environment.get(name)
        if isinstance(local, LocalValue):
            where = f"line {node.lineno}: the call {ast.unparse(node)}"
            if keywords:
                raise Unreadable(f"{where} passes keywords to a local function")
            return PythonReader(self.scope, local.bind(arguments, self.environment, where), self.modules).run(local.body)
        if name in SHAPE_ONLY:
            return arguments[0]
        if name in STACKING:
            gathered = arguments[0] if len(arguments) == 1 and isinstance(arguments[0], tuple) else tuple(arguments)
            modes_of_one_variable = keywords.get("axis") == -1 and len(set(gathered)) == 1
            return gathered[0] if modes_of_one_variable else tuple(gathered)
        if name in FUNCTIONS:
            return apply_function(name, arguments, keywords, f"line {node.lineno}: the call {ast.unparse(node)}")
        raise Unreadable(f"line {node.lineno}: the call {ast.unparse(node)}")


def _literal(keyword: ast.keyword):
    """The constant a call passes as *keyword*, such as `axis=-1`."""
    try:
        return ast.literal_eval(keyword.value)
    except ValueError as error:
        raise Unreadable(f"line {keyword.value.lineno}: the keyword value {ast.unparse(keyword)}") from error


def _imported_modules(tree) -> frozenset:
    """The names the module's imports bind, which an attribute chain may start from."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
    return frozenset(names)


def read_python(code: str, model, format: str) -> Readback:
    """Recover the derivatives a generated Python module computes.

    Finds the format's entry point, binds its arguments to the model's inputs, and interprets the body as straight-line assignments. The state array is read by position against the model's declared order, and a coupling array by position or by the row each input reads (`PYTHON_ENTRY`), so an emitter that swapped two state variables, or bound a coupling input to another input's row, would produce a different expression rather than the same one under another name.
    """
    tree = ast.parse(code)
    entry, roles = PYTHON_ENTRY[format]
    function = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == entry), None)
    if function is None:
        raise Unreadable(f"no function named `{entry}`")
    scope = ReadingScope(model, modes_flattened=format in MODES_FLATTENED)
    reader = PythonReader(scope, modules=_imported_modules(tree))
    arguments = function.args.args
    defaults = dict(zip(reversed(arguments), reversed(function.args.defaults), strict=False))
    for argument in arguments:
        name = argument.arg
        if name in roles:
            reader.environment[name] = ModelInput(roles[name])
        elif name in scope.symbols or argument not in defaults:
            reader.environment[name] = scope.symbol(name)
        else:
            reader.assign(ast.Name(id=name), reader.value(defaults[argument]))
    returned = reader.run(function.body)
    derivatives = returned[0] if isinstance(returned, tuple) and returned and isinstance(returned[0], tuple) else returned
    if (
        not isinstance(derivatives, tuple)
        or len(derivatives) != len(scope.states)
        or not all(isinstance(derivative, sp.Basic) for derivative in derivatives)
    ):
        raise Unreadable(f"returns {derivatives!r}, not one derivative for each of {len(scope.states)} state variables")
    return Readback(dict(zip(scope.states, derivatives, strict=True)), reader.pinned)
