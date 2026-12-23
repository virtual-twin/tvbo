"""SymPy's two string parsers, for text that may come from anyone.

SymPy reads an expression by running it as Python (its own documentation says not to use it on unsanitized input), so an equation such as `open('x', 'w')` would act instead of being refused. tvbo reads equations from records other people wrote, so every reader of a string goes through [`sympify`](#sympify) or [`parse_expr`](#parse_expr) here, which take the same arguments as SymPy's and refuse text that is more than mathematics before SymPy sees it.
"""

from __future__ import annotations

import builtins
import io
import re
import tokenize
import unicodedata
from collections.abc import Collection, Mapping
from functools import cache

import sympy
from sympy.core.basic import Basic
from sympy.matrices import MatrixBase
from sympy.parsing import sympy_parser

MATHEMATICAL_FUNCTIONS = frozenset(
    "N S abs cbrt cse denom diag diff div divmod expand eye factor gcd im integrate lcm len limit max min numer ones permutedims pow product quo re real_root rem root round simplify sqrt sum summation tensorcontraction tensorproduct trace transpose zeros".split()
)
"""The names SymPy or Python defines as plain functions that an equation may use. SymPy's own functions such as `exp` are classes and need no listing."""

BINDING = frozenset({"lambda", "for", ":="})
"""What gives a name another meaning inside an expression, so that `Symbol` or a declared function would no longer be what its name says."""

_LAYOUT = frozenset({tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT})
"""The tokens Python skips between two parts of an expression, as in `x.` and `name` on two lines."""

_WORD = re.compile(r"""(['"])([A-Za-z_]\w*)\1""")


class NotMathematicsError(ValueError):
    """An expression holds something that is not mathematics and that Python would act on."""


@cache
def _namespace() -> dict:
    """What an undeclared name means to SymPy's parser: everything `from sympy import *` brings and Python's built-in functions."""
    names = {name: obj for name, obj in vars(builtins).items() if callable(obj)}
    exec("from sympy import *", names)
    return names


def _is_mathematics(name: str) -> bool:
    """Whether an undeclared `name` may stand in an equation: a mathematical object, or a name nobody defines, which SymPy reads as a symbol, as it does Python's classes."""
    if name.startswith("__"):
        return False
    known = _namespace().get(name)
    if name in MATHEMATICAL_FUNCTIONS or not callable(known) or isinstance(known, Basic):
        return True
    if isinstance(known, type):
        return issubclass(known, (Basic, MatrixBase)) or known.__module__ == "builtins"
    return (getattr(known, "__module__", None) or "").startswith("sympy.functions.")


def _is_text_argument(tokens: list[tokenize.TokenInfo], at: int, callees: list[str]) -> bool:
    """Whether the quoted text at `at` is one word and a whole argument of a named call, the innermost of `callees`, as in `get_window('hann', 16)`. Standing alone, a word cannot be joined into other text; and because SymPy looks a word up as an expression, it must be mathematics too, except for `Symbol`, which only takes it as a name."""
    word = _WORD.fullmatch(tokens[at].string)
    callee = callees[-1] if callees else ""
    alone = tokens[at - 1].string in ("(", ",") and at + 1 < len(tokens) and tokens[at + 1].string in (",", ")")
    return bool(word and callee and alone) and (callee == "Symbol" or _is_mathematics(word[2]))


def require_mathematics(text: str, declared: Collection[str] = ()) -> None:
    """Raises [`NotMathematicsError`](#NotMathematicsError) when `text` holds more than mathematics: quoted text that is not a word given to a function (`welch(x, 'density')` is allowed), an attribute (`x.name`), a construct that binds a name (`BINDING`), or a name such as `open` that is a function of Python or SymPy and not of mathematics. A name in `declared` means what the caller says it means. Text SymPy cannot split into tokens passes, since SymPy refuses it before running anything."""
    shown = text if len(text) <= 80 else f"{text[:77]}..."

    def refuse(reason: str):
        raise NotMathematicsError(f"{shown!r} is not a mathematical expression: {reason}.")

    try:
        tokens = [t for t in tokenize.generate_tokens(io.StringIO(text.strip()).readline) if t.type not in _LAYOUT]
    except (tokenize.TokenError, SyntaxError):
        return
    callees: list[str] = []
    for at, token in enumerate(tokens):
        before = tokens[at - 1] if at else None
        if token.string in BINDING:
            refuse(f"{token.string!r} gives a name another meaning")
        if token.string in ("(", "[", "{"):
            called = token.string == "(" and before is not None and before.type == tokenize.NAME
            callees.append(before.string if called else "")
        elif token.string in (")", "]", "}") and callees:
            callees.pop()
        elif token.type == tokenize.STRING or tokenize.tok_name[token.type].startswith("FSTRING"):
            if not _is_text_argument(tokens, at, callees):
                refuse("it holds quoted text")
        elif token.type == tokenize.NAME:
            name = unicodedata.normalize("NFKC", token.string)
            if before is not None and before.string == ".":
                refuse(f"it reads the attribute {name!r}")
            if name not in declared and not _is_mathematics(name):
                refuse(f"{name!r} is not a function of mathematics")


def _texts(value):
    """Every string in `value`, which SymPy also reads as expressions when they stand in a list or a mapping."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        yield from _texts([*value.keys(), *value.values()])
    elif isinstance(value, list | tuple | set | frozenset):
        for item in value:
            yield from _texts(item)


def sympify(a, locals=None, **options):
    """`sympy.sympify`, once [`require_mathematics`](#require_mathematics) accepts `a` or, for a collection, every string in it."""
    for text in _texts(a):
        require_mathematics(text.replace("\n", ""), locals or ())
    return sympy.sympify(a, locals=locals, **options)


def parse_expr(s: str, local_dict=None, **options):
    """`sympy.parsing.sympy_parser.parse_expr`, once [`require_mathematics`](#require_mathematics) accepts `s`."""
    require_mathematics(s, {*(local_dict or ()), *(options.get("global_dict") or ())})
    return sympy_parser.parse_expr(s, local_dict=local_dict, **options)
