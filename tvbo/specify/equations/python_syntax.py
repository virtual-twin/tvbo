"""Turns the conditionals, comparisons and array calls of Python source into the calls an equation is parsed from."""

import ast
import builtins
import io
import keyword
import re
import tokenize
import types
from collections.abc import Collection

from sympy import Ne, Piecewise, Symbol, true
from sympy.logic.boolalg import Boolean

from tvbo.specify.equations.array_functions import ARRAY_FUNCTIONS

_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
"""The binary operators that do arithmetic on their operands; ``&`` and ``|`` combine truth values in SymPy, and ``@`` is ``matmul``."""


_EQUALITIES = {ast.Eq: "Eq", ast.NotEq: "Ne"}
"""The SymPy relation each equality operator names. SymPy reads a bare ``x == y`` as a structural test of the two expressions, ``False`` for two different symbols, so an equality is spelled out wherever it stands, a ``Piecewise`` condition included."""


_BUILTIN_FUNCTIONS = frozenset(name for name, obj in vars(builtins).items() if isinstance(obj, types.BuiltinFunctionType))
"""The names SymPy's parser resolves to a Python builtin function where no vocabulary binds them, ``bin`` and ``hex`` among them, which no SymPy expression can hold."""


_UNCALLED_BUILTIN = re.compile(rf"\b(?:{'|'.join(sorted(_BUILTIN_FUNCTIONS))})\b(?!\s*\()")
"""A name of :data:`_BUILTIN_FUNCTIONS` that is not called, the only way one can stand as an axis or a name argument."""


_EXPRESSION_KEYWORDS = frozenset({"True", "False", "None", "and", "or", "not", "if", "else", "lambda", "for", "in", "is"})
"""The Python keywords a Python expression holds as syntax: the three constants, the boolean operators, a conditional, a ``lambda``, and the words of a comprehension, a membership test and an identity test. Every other keyword, ``pass``, ``class`` or ``return``, stands in an expression only as a name."""


def _is_python(expression: str) -> bool:
    """Whether *expression* is a Python expression."""
    try:
        ast.parse(expression, mode="eval")
    except SyntaxError:
        return False
    return True


def _refuse_keyword_names(expression: str) -> None:
    """Refuse *expression*, a text that is not Python, where it reads a Python keyword as a name, naming the first: a keyword no expression holds as syntax (:data:`_EXPRESSION_KEYWORDS`) wherever it stands, the axis ``pass`` of ``nanmean(x, pass)``, and one an expression does hold, the ``lambda`` of ``lambda * x``, where the text is Python once that word is read as a name. Python, and SymPy's parser after it, would refuse either without naming it; a text that is not Python for another reason as well, implicit multiplication (``2 lambda``), is left to SymPy's parser."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(expression).readline))
    except (tokenize.TokenError, SyntaxError):
        return
    for word in (t for t in tokens if t.type == tokenize.NAME and keyword.iskeyword(t.string)):
        named = (t._replace(string="_" * len(t.string)) if t is word else t for t in tokens)
        if word.string not in _EXPRESSION_KEYWORDS or _is_python(tokenize.untokenize(named)):
            raise ValueError(
                f"{word.string!r} is a reserved word of Python, which an expression cannot read as a name; name it otherwise."
            )


_RENAMED = {"maximum": "Max", "minimum": "Min", "heaviside": "Heaviside"}
"""The array libraries' element-wise names of functions SymPy names itself."""


CHOICES = frozenset({"where", "ifelse"})
"""The functions that choose between two values by a condition, NumPy's and JAX's ``where`` and Julia's ``ifelse``: each is a ``Piecewise`` of two branches."""


_ARRAY_MODULES = frozenset({"np", "jnp", "numpy"})
"""The module names an array function may be written under, as in ``jnp.where``."""


_CONDITIONAL = re.compile(rf"\b(?:if|and|or|not|{'|'.join(sorted(CHOICES | _RENAMED.keys()))})\b")
"""A word of :class:`_ArraySyntax`'s conditionals."""


_CONNECTIVES = {ast.And: "And", ast.Or: "Or"}
"""The SymPy function each boolean operator names. Python evaluates ``and``, ``or``, ``not`` and a chained ``a < b < c`` by the truth of their operands, which a SymPy relation of symbols has none of."""


_TRUTHS = frozenset({"And", "Or", "Not", "Xor", "Eq", "Ne", "Lt", "Le", "Gt", "Ge"}) | {
    name for name, function in ARRAY_FUNCTIONS.items() if issubclass(function, Boolean)
}
"""The functions whose value is a truth value."""


def _is_truth(node) -> bool:
    """Whether *node* states a truth value: a comparison, a combination by ``and``, ``or``, ``not``, ``&``, ``|`` or ``~``, which SymPy reads as one of truth values whatever it combines, or a call of :data:`_TRUTHS`."""
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        return isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.Not, ast.Invert))
    if isinstance(node, ast.Call):
        return getattr(node.func, "id", None) in _TRUTHS
    return isinstance(node, (ast.Compare, ast.BoolOp)) or (isinstance(node, ast.Constant) and isinstance(node.value, bool))


def _call(name: str, *args) -> ast.Call:
    return ast.Call(func=ast.Name(name, ast.Load()), args=list(args), keywords=[])


def _choice(condition, value, otherwise) -> ast.Call:
    """``Piecewise((value, condition), (otherwise, True))``; a *condition* that is a number, as an array library lets a mask be, holds where it is not zero."""
    if not (_is_truth(condition) or isinstance(condition, ast.Name)):
        condition = ast.Compare(condition, [ast.NotEq()], [ast.Constant(0)])
    branches = ((value, condition), (otherwise, ast.Constant(True)))
    return _call("Piecewise", *(ast.Tuple(list(branch), ast.Load()) for branch in branches))


def piecewise_of(condition, value, otherwise):
    """The choice :func:`_choice` writes, for a call of :data:`CHOICES` in text that is not Python syntax (implicit multiplication, ``where(x > 0, 2x, 0)``), which only SymPy's parser reads."""
    if not isinstance(condition, (Boolean, Symbol)):
        condition = Ne(condition, 0)
    return Piecewise((value, condition), (otherwise, true))


class _ArraySyntax(ast.NodeTransformer):
    """Writes the array syntax and the conditionals a SymPy expression cannot hold in terms it can, and records in ``changed`` whether it wrote anything; a call of a name in *defined*, a function of the caller's own, is left as it is.

    Every spelling of a choice is one ``Piecewise``: ``a if c else b``, ``where(c, a, b)`` and ``ifelse(c, a, b)`` (:data:`CHOICES`), also under the name of an array module (``jnp.where``). ``and``, ``or``, ``not`` and a chained comparison become ``And``, ``Or`` and ``Not``, and ``maximum``, ``minimum`` and ``heaviside`` the SymPy functions of that meaning (:data:`_RENAMED`).

    ``a @ b`` becomes ``matmul(a, b)``, the array product the vocabulary names, since a SymPy symbol has no ``@``. A comparison that arithmetic applies to, the ``p <= alpha`` of ``(p <= alpha) * mask``, becomes ``Piecewise((1, p <= alpha), (0, True))``, 1 where it holds and 0 where not, since a SymPy relational is a truth value and takes no arithmetic. A comparison anywhere else (a ``Piecewise`` condition, an index, an argument of ``any``) stays a comparison. Wherever it stands, ``==`` becomes ``Eq`` and ``!=`` becomes ``Ne`` (:data:`_EQUALITIES`). A name in an axis or a name position (:data:`tvbo.specify.elaboration.axis_calls.AXIS_ARGUMENTS`, :data:`tvbo.specify.elaboration.axis_calls.NAME_ARGUMENTS`) that a Python builtin function holds becomes ``Symbol("<name>")``, so ``sum(x, bin)`` reads the axis ``bin`` rather than the builtin (:data:`_BUILTIN_FUNCTIONS`).
    """

    def __init__(self, defined: Collection[str] = ()):
        self.changed = False
        self.defined = defined

    def visit_IfExp(self, node):
        self.changed = True
        return self.visit(_choice(node.test, node.body, node.orelse))

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        self.changed = True
        return _call(_CONNECTIVES[type(node.op)], *node.values)

    def visit_Call(self, node):
        from tvbo.specify.elaboration.axis_calls import AXIS_ARGUMENTS, NAME_ARGUMENTS

        func = node.func
        qualified = isinstance(func, ast.Attribute) and getattr(func.value, "id", None) in _ARRAY_MODULES
        name = func.attr if qualified else getattr(func, "id", None)
        if name not in self.defined:
            if name in CHOICES and len(node.args) == 3 and not node.keywords:
                self.changed = True
                return self.visit(_choice(*node.args))
            if name in _RENAMED:
                self.changed = True
                node.func = ast.Name(_RENAMED[name], ast.Load())
        at = AXIS_ARGUMENTS.get(name, NAME_ARGUMENTS.get(name))
        if at is not None and len(node.args) > at and getattr(node.args[at], "id", None) in _BUILTIN_FUNCTIONS:
            self.changed = True
            node.args[at] = _call("Symbol", ast.Constant(node.args[at].id))
        self.generic_visit(node)
        return node

    def visit_BinOp(self, node):
        if isinstance(node.op, _ARITHMETIC):
            node.left, node.right = self._indicator(node.left), self._indicator(node.right)
        self.generic_visit(node)
        if isinstance(node.op, ast.MatMult):
            self.changed = True
            return _call("matmul", node.left, node.right)
        return node

    def visit_UnaryOp(self, node):
        if isinstance(node.op, (ast.UAdd, ast.USub)):
            node.operand = self._indicator(node.operand)
        self.generic_visit(node)
        if isinstance(node.op, ast.Not):
            self.changed = True
            return _call("Not", node.operand)
        return node

    def visit_Compare(self, node):
        if len(node.ops) > 1:
            self.changed = True
            operands = [node.left, *node.comparators]
            links = (ast.Compare(a, [op], [b]) for a, op, b in zip(operands, node.ops, operands[1:], strict=False))
            return self.visit(_call("And", *links))
        self.generic_visit(node)
        relation = _EQUALITIES.get(type(node.ops[0]))
        if relation is None:
            return node
        self.changed = True
        return _call(relation, node.left, node.comparators[0])

    def _indicator(self, node):
        """*node* as the 0/1 ``Piecewise`` of the truth value it is, or as it is when it is none."""
        if not _is_truth(node) or isinstance(node, ast.Constant):
            return node
        self.changed = True
        return _choice(node, ast.Constant(1), ast.Constant(0))


def array_syntax(expression: str, defined: Collection[str] = ()) -> str:
    """*expression* as the SymPy parser can read it (:class:`_ArraySyntax`), or unchanged when it holds nothing to rewrite or is not Python syntax (implicit multiplication, ``2x``, which only the SymPy parser reads), unless it is not Python because it reads a Python keyword as a name, which is refused by that name (:func:`_refuse_keyword_names`). A function of the caller's own whose name is one the rewriting reads, a model's ``heaviside``, is named in *defined* and kept.

    :func:`parse_eq` applies it to every expression, so an equation reads alike wherever it is declared.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        _refuse_keyword_names(expression)
        return expression
    if not any(mark in expression for mark in "@<>=") and not (
        _UNCALLED_BUILTIN.search(expression) or _CONDITIONAL.search(expression)
    ):
        return expression
    rewriter = _ArraySyntax(defined)
    tree = rewriter.visit(tree)
    return ast.unparse(tree) if rewriter.changed else expression
