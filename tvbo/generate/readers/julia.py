"""Reads the derivatives a generated Julia model states, with tree-sitter."""

from __future__ import annotations

import operator

import sympy as sp

from tvbo.generate.readers.expressions import (
    ARITHMETIC,
    COMPARISONS,
    FUNCTIONS,
    MODES_FLATTENED,
    UNARY,
    LocalValue,
    Readback,
    ReadingScope,
    Unreadable,
    apply_function,
    piecewise_of,
)
from tvbo.specify.equations.array_functions import ARRAY_FUNCTIONS

JULIA_CONSTANTS = {"pi": sp.pi, "π": sp.pi, "ℯ": sp.E, "Inf": sp.oo}
"""The constants Julia's `Base` defines; Euler's number is `ℯ`, so a bare `e` is an unbound name, as it is when the code runs."""


_JULIA_BINARY = {
    **ARITHMETIC,
    **COMPARISONS,
    "//": operator.truediv,
    "%": lambda a, b: a - b * sp.sign(a / b) * sp.floor(sp.Abs(a / b)),  # Julia's `%` is `rem`, truncated toward zero
    "&&": sp.And,
    "||": sp.Or,
    "&": sp.And,
    "|": sp.Or,
}


def julia_parser():
    """A tree-sitter parser for Julia source; reading Julia needs `tvbo[julia]`."""
    try:
        import tree_sitter
        import tree_sitter_julia
    except ImportError as error:
        raise ImportError("Reading generated Julia needs tree-sitter: install `tvbo[julia]`.") from error
    return tree_sitter.Parser(tree_sitter.Language(tree_sitter_julia.language()))


class _JuliaReader:
    """Interprets a Julia function body over an environment of SymPy values."""

    def __init__(self, scope: ReadingScope, arguments: list[str]):
        self.scope = scope
        self.derivative_array, self.state_array, self.parameters = arguments[:3]
        self.environment: dict = {name: scope.symbol(name) for name in arguments[3:]}
        self.derivatives: dict = {}

    def run(self, statements) -> None:
        for statement in statements:
            if statement.type == "assignment" or (
                statement.type == "compound_assignment_expression" and statement.children[1].text == b".="
            ):
                target, _, value = statement.children
                self.assign(target, value)
            elif statement.type not in ("identifier", "line_comment"):
                raise Unreadable(f"line {statement.start_point[0] + 1}: a {statement.type} statement")

    def assign(self, target, value) -> None:
        text = value.text.decode()
        if target.type == "tuple_expression" and text == self.parameters:
            for name in self.names(target):
                self.environment[name] = self.scope.symbol(name)
        elif target.type in ("open_tuple", "tuple_expression") and text == self.state_array:
            for index, name in enumerate(self.names(target)):
                self.environment[name] = self.scope.state(index)
        elif target.type == "index_expression" and target.children[0].text.decode() == self.derivative_array:
            self.derivatives[str(self.entry(target, self.derivative_array))] = self.value(value)
        elif target.type == "identifier":
            self.environment[target.text.decode()] = self.value(value)
        elif target.type == "call_expression":
            self.environment[target.children[0].text.decode()] = LocalValue(self.names(target.children[1]), value)
        else:
            raise Unreadable(f"line {target.start_point[0] + 1}: an assignment to {target.text.decode()}")

    @staticmethod
    def names(node) -> list[str]:
        return [child.text.decode() for child in node.children if child.type == "identifier"]

    def entry(self, node, array: str):
        """The state variable that `array[i]`, or the slice `array[first:last]` over its modes, belongs to."""
        where = f"line {node.start_point[0] + 1}: {node.text.decode()}"
        subscripts = node.children[1].named_children if node.type == "index_expression" else []
        if len(subscripts) != 1 or node.children[0].text.decode() != array:
            raise Unreadable(f"{where} is not an entry of `{array}`")
        if subscripts[0].type == "integer_literal":
            return self.scope.state(int(subscripts[0].text) - 1)
        bounds = subscripts[0].named_children if subscripts[0].type == "range_expression" else []
        if len(bounds) == 2 and all(bound.type == "integer_literal" for bound in bounds):
            first, last = (int(bound.text) for bound in bounds)
            if last - first + 1 == self.scope.stride:
                return self.scope.state(first - 1)
        raise Unreadable(f"{where} is not one state variable")

    def columns_of(self, node):
        """The mode-coupling matrix `A` where *node* is `reduce(hcat, A)`, else `None`.

        `reduce(hcat, A)` stacks the rows of `A` as columns, so `reduce(hcat, A) * x` is `x` contracted with the first index of `A`: the specification's `mode_dot(x, A)`.
        """
        while node.type == "parenthesized_expression" and node.named_child_count == 1:
            node = node.named_children[0]
        if node.type != "call_expression" or node.children[0].text != b"reduce":
            return None
        arguments = node.children[-1].named_children
        if len(arguments) != 2 or arguments[0].text != b"hcat":
            return None
        return self.value(arguments[1])

    def value(self, node):  # noqa: C901 — one branch per expression node kind
        text = node.text.decode()
        if node.type == "integer_literal":
            return sp.Integer(text)
        if node.type == "float_literal":
            return sp.Float(float(text))  # the Float64 the literal denotes, which its decimal digits only round to
        if node.type == "boolean_literal":
            return sp.true if text == "true" else sp.false
        if node.type == "identifier":
            if text in self.environment:
                return self.environment[text]
            if text in JULIA_CONSTANTS:
                return JULIA_CONSTANTS[text]
            raise Unreadable(f"line {node.start_point[0] + 1}: `{text}` is read before anything binds it")
        if node.type == "parenthesized_expression" and node.named_child_count == 1:
            return self.value(node.named_children[0])
        if node.type == "binary_expression":
            left, operator, right = node.children
            spelling = operator.text.decode().lstrip(".") or "."
            matrix = self.columns_of(left)
            if matrix is not None and operator.text == b"*":
                return ARRAY_FUNCTIONS["mode_dot"](self.value(right), matrix)
            if spelling in _JULIA_BINARY:
                return _JULIA_BINARY[spelling](self.value(left), self.value(right))
        if node.type == "unary_expression":
            operator, operand = node.children
            spelling = operator.text.decode().lstrip(".")
            if spelling in UNARY:
                return UNARY[spelling](self.value(operand))
        if node.type == "ternary_expression":
            condition, when_true, when_false = node.named_children
            return piecewise_of(self.value(condition), self.value(when_true), self.value(when_false))
        if node.type == "index_expression":
            return self.entry(node, self.state_array)
        if node.type == "macrocall_expression" and node.children[0].text.decode() == "@view":
            return self.entry(node.children[1].named_children[0], self.state_array)
        if node.type in ("call_expression", "broadcast_call_expression"):
            name = node.children[0].text.decode().rpartition(".")[2]
            arguments = [self.value(argument) for argument in node.children[-1].named_children]
            local = self.environment.get(name)
            if isinstance(local, LocalValue):
                outer = self.environment
                self.environment = local.bind(arguments, outer, f"line {node.start_point[0] + 1}: {text}")
                try:
                    return self.value(local.body)
                finally:
                    self.environment = outer
            if name in ("-", "+") and len(arguments) == 1:
                return UNARY[name](arguments[0])
            if name == "sum" and len(arguments) == 1:
                return ARRAY_FUNCTIONS["mode_sum"](arguments[0])  # a state is a vector over the modes
            if name in FUNCTIONS:
                return apply_function(name, arguments, {}, f"line {node.start_point[0] + 1}: {text}")
        raise Unreadable(f"line {node.start_point[0] + 1}: the expression {text}")


def read_julia(code: str, model, format: str) -> Readback:
    """Recover the derivatives a generated Julia in-place function writes into its first argument.

    The function is the first one in the file whose name ends in `!`, with the signature `(dx, x, p, t)`. Julia's broadcasting dots are dropped, since `a .+ b` and `a + b` state the same arithmetic on the per-node values the specification describes.
    """
    tree = julia_parser().parse(code.encode())
    function = next((node for node in tree.root_node.children if node.type == "function_definition"), None)
    if function is None or tree.root_node.has_error:
        raise Unreadable("the source is not a Julia module with a function definition")
    signature = function.child_by_field_name("signature") or function.named_children[0]
    call = signature.named_children[0]
    arguments = [
        (argument.named_children[0] if argument.type == "named_argument" else argument).text.decode()
        for argument in call.named_children[1].named_children
    ]
    if len(arguments) < 3:
        raise Unreadable(f"the function takes {arguments}, not (dx, x, p, t)")
    scope = ReadingScope(model, modes_flattened=format in MODES_FLATTENED)
    reader = _JuliaReader(scope, arguments)
    reader.run([node for node in function.named_children if node != signature])
    return Readback(reader.derivatives)
