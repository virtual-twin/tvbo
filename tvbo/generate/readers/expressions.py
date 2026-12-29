"""What the readers of generated code share: the functions and operators a target may spell, and the state, parameters and locals an expression is read against."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from tvbo.specify.equations.array_functions import ARRAY_FUNCTIONS

PRECISION = 30


TOLERANCE = 1e-12


class Unreadable(Exception):
    """The emitted source contains something the reader does not interpret."""


@dataclass
class Readback:
    """What a reader recovered: each state variable's derivative, and the inputs the code fixes to a constant."""

    derivatives: dict
    pinned: dict = field(default_factory=dict)


def piecewise_of(condition, when_true, when_false):
    """The conditional a target writes as a choice between two values."""
    return sp.Piecewise((when_true, condition), (when_false, True))


def _heaviside(argument):
    """LEMS's `H` as jLEMS and PyLEMS evaluate it: 1 above zero, 0 below, and 0.5 at zero."""
    if argument.is_Relational or isinstance(argument, sp.logic.boolalg.BooleanFunction):
        raise Unreadable(f"H({argument}) hands a condition to a function that takes a number")
    return sp.Piecewise((1, argument > 0), (sp.Rational(1, 2), sp.Eq(argument, 0)), (0, True))


def _reduce_over_modes(operand, **keywords):
    """`sum(x, axis=-1, keepdims=True)`, the only reduction the dynamics emitters write."""
    if keywords != {"axis": -1, "keepdims": True}:
        raise Unreadable(f"a sum with arguments {keywords} is not the mode sum")
    return ARRAY_FUNCTIONS["mode_sum"](operand)


def _conjunction(conditions, axis=0):
    """`all([a, b], axis=0)` and `logical_and.reduce((a, b))`: every listed condition holds."""
    return sp.And(*conditions)


FUNCTIONS = {
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "pow": sp.Pow,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "arcsin": sp.asin,
    "asin": sp.asin,
    "arccos": sp.acos,
    "acos": sp.acos,
    "arctan": sp.atan,
    "atan": lambda *arguments: sp.atan(*arguments) if len(arguments) == 1 else sp.atan2(*arguments),
    "arctan2": sp.atan2,
    "atan2": sp.atan2,
    "abs": sp.Abs,
    "sign": sp.sign,
    "erf": sp.erf,
    "erfc": sp.erfc,
    "floor": sp.floor,
    "ceil": sp.ceiling,
    "mod": sp.Mod,
    "minimum": sp.Min,
    "min": sp.Min,
    "maximum": sp.Max,
    "max": sp.Max,
    "less": sp.Lt,
    "less_equal": sp.Le,
    "greater": sp.Gt,
    "greater_equal": sp.Ge,
    "equal": sp.Eq,
    "not_equal": sp.Ne,
    "logical_and": sp.And,
    "logical_or": sp.Or,
    "logical_not": sp.Not,
    "all": _conjunction,
    "logical_and.reduce": _conjunction,
    "where": piecewise_of,
    "ifelse": piecewise_of,
    "H": _heaviside,
    "dot": ARRAY_FUNCTIONS["mode_dot"],
    "sum": _reduce_over_modes,
}
"""Every function name a reader accepts, in any backend's spelling, as the SymPy object it means."""


SHAPE_ONLY = {"asarray", "atleast_1d", "atleast_2d", "broadcast_to", "moveaxis", "full_like", "float", "squeeze"}
"""Calls that change an array's shape and leave its value alone, read as their first argument."""


STACKING = {"array", "stack", "broadcast_arrays", "concatenate"}
"""Calls that gather values into one array, read as the tuple of what they gather."""


class ModelInput:
    """A function argument the emitted code reads its inputs from."""

    def __init__(self, role: str):
        self.role = role


@dataclass
class LocalValue:
    """A function the emitted code defines beside its derivatives, called with the bindings in force at the call."""

    formals: list[str]
    body: Any

    def bind(self, arguments: list, environment: dict, where: str) -> dict:
        """*environment* with each formal bound to its argument; *where* names the call in the refusal."""
        if len(self.formals) != len(arguments):
            raise Unreadable(f"{where} does not bind the arguments of a local function one to one")
        return {**environment, **dict(zip(self.formals, arguments, strict=True))}


class ReadingScope:
    """The model's declared names, as the symbols its own equations were parsed against."""

    def __init__(self, model, modes_flattened: bool = False):
        self.model = model
        self.stride = int(model.number_of_modes or 1) if modes_flattened else 1
        self.symbols = model.symbolic_system.scope()
        self.states = [str(name) for name in model.state_variables]
        self.inputs = list(model.coupling_inputs or {})

    def symbol(self, name: str):
        """The symbol the model declares as *name*, refused where it declares none."""
        resolved = self.symbols.get(name)
        if not isinstance(resolved, sp.Basic):
            raise Unreadable(f"reads `{name}`, which the model does not declare")
        return resolved

    def state(self, index: int):
        """The state that entry *index* of the state vector holds."""
        index = index // self.stride
        if not 0 <= index < len(self.states):
            raise Unreadable(f"reads state entry {index}, and the model declares {len(self.states)}")
        return self.symbol(self.states[index])

    def row(self, index: int, bound: str | None = None):
        """The coupling input that row *index* of the coupling array stands for (`coupling_array_rows`): *bound*, the input the code binds the row to, where that input reads this row, else the first input that does, so a row bound to another input reads as the input it belongs to."""
        from tvbo.specify.elaboration.coupling import coupling_array_rows

        readers = [name for name, row in coupling_array_rows(self.model).items() if row == index]
        if not readers:
            raise Unreadable(f"reads coupling row {index}, which no coupling input of the model reads")
        return self.symbol(bound if bound in readers else readers[0])

    def pin(self, pinned: dict, name: str, value) -> None:
        """Record that the code fixes the coupling input *name* to a constant instead of reading it."""
        if name in self.inputs and isinstance(value, sp.Basic) and value.is_number:
            pinned[self.symbol(name)] = value


MODES_FLATTENED = {"tvboptim", "julia"}
"""Formats whose state vector holds one entry per mode of each state variable, variable by variable."""


ARITHMETIC = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv, "^": operator.pow}


COMPARISONS = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge, "==": sp.Eq, "!=": sp.Ne}


UNARY = {"-": operator.neg, "+": operator.pos, "!": sp.Not}
"""The operators both languages spell alike, by spelling."""


def apply_function(name: str, arguments: list, keywords: dict, where: str):
    """`FUNCTIONS[name]` of *arguments*; arguments the function does not take make the call unreadable, named by *where*."""
    try:
        return FUNCTIONS[name](*arguments, **keywords)
    except TypeError as error:
        raise Unreadable(f"{where} does not take these arguments: {error}") from error
