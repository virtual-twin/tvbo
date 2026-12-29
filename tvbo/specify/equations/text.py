"""SymPy's two string parsers, for text that may come from anyone.

SymPy reads an expression by running it as Python (its own documentation says not to use it on unsanitized input), so an equation such as `open('x', 'w')` would act instead of being refused. tvbo reads equations from records other people wrote, so every reader of a string goes through [`sympify`](#sympify) or [`parse_expr`](#parse_expr) here, which take the same arguments as SymPy's and refuse text that is more than mathematics before SymPy sees it. The values substituted into an equation go through [`mathematical_values`](#mathematical_values), the text written into generated code through [`require_writable`](#require_writable), and an equation written there as it stands through [`require_inert`](#require_inert).
"""

from __future__ import annotations

import ast
import builtins
import io
import math
import re
import tokenize
import unicodedata
from collections.abc import Collection, Iterator, Mapping
from functools import cache

import sympy
from sympy.core.basic import Basic
from sympy.matrices import MatrixBase
from sympy.parsing import sympy_parser

MATHEMATICAL_FUNCTIONS = frozenset(
    "N S abs all any cbrt cse denom diag diff div divmod expand eye factor gcd im integrate lcm len limit max min numer ones permutedims pow product quo re real_root rem root round simplify sqrt sum summation tensorcontraction tensorproduct trace transpose zeros".split()
)
"""The names SymPy or Python defines as plain functions that an equation may use. SymPy's own functions such as `exp` are classes and need no listing."""

BINDING = frozenset({"lambda", "for", ":="})
"""What gives a name another meaning inside an expression, so that `Symbol` or a declared function would no longer be what its name says."""

_LAYOUT = frozenset({tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT})
"""The tokens Python skips between two parts of an expression, as in `x.` and `name` on two lines."""

_WORD = re.compile(r"""(['"])([A-Za-z_]\w*)\1""")


MOST_DIGITS = 10_000
"""The most digits a whole number an expression states may have. SymPy computes `9**9**9` exactly, however long that takes."""


class NotMathematicsError(ValueError):
    """An expression holds something that is not mathematics and that Python would act on."""


@cache
def namespace() -> dict:
    """What an undeclared name means to SymPy's parser: everything `from sympy import *` brings and Python's built-in functions."""
    names = {name: obj for name, obj in vars(builtins).items() if callable(obj)}
    exec("from sympy import *", names)
    return names


def _is_mathematics(name: str) -> bool:
    """Whether an undeclared `name` may stand in an equation: a mathematical object, or a name nobody defines, which SymPy reads as a symbol, as it does Python's classes."""
    if name.startswith("__"):
        return False
    known = namespace().get(name)
    if name in MATHEMATICAL_FUNCTIONS or not callable(known) or isinstance(known, Basic):
        return True
    if isinstance(known, type):
        return issubclass(known, (Basic, MatrixBase)) or known.__module__ == "builtins"
    return (getattr(known, "__module__", None) or "").startswith("sympy.functions.")


def _refusal(text: str, reason: str) -> NotMathematicsError:
    """The error that says why `text` is refused, quoting its start."""
    shown = text if len(text) <= 80 else f"{text[:77]}..."
    return NotMathematicsError(f"{shown!r} is not a mathematical expression: {reason}.")


def _is_text_argument(tokens: list[tokenize.TokenInfo], at: int, callees: list[str]) -> bool:
    """Whether the quoted text at `at` is one word and a whole argument of a named call, the innermost of `callees`, as in `get_window('hann', 16)`. Standing alone, a word cannot be joined into other text; and because SymPy looks a word up as an expression, it must be mathematics too, except for `Symbol`, which only takes it as a name."""
    word = _WORD.fullmatch(tokens[at].string)
    callee = callees[-1] if callees else ""
    alone = tokens[at - 1].string in ("(", ",") and at + 1 < len(tokens) and tokens[at + 1].string in (",", ")")
    return bool(word and callee and alone) and (callee == "Symbol" or _is_mathematics(word[2]))


def _digits(part: ast.AST) -> float:
    """An upper estimate of the decimal digits of the whole number `part` states, 0 where it holds a name, a call or a decimal number, whose arithmetic is cheap."""
    if isinstance(part, ast.Constant) and type(part.value) is int:
        return math.log10(max(abs(part.value), 1))
    if isinstance(part, ast.UnaryOp):
        return _digits(part.operand)
    if not isinstance(part, ast.BinOp):
        return 0.0
    left, right = _digits(part.left), _digits(part.right)
    if isinstance(part.op, ast.Pow):
        return left * 10**right if right < 8 else math.inf if left else 0.0
    return left + right if isinstance(part.op, ast.Mult) else max(left, right) + 1


def require_mathematics(text: str, declared: Collection[str] = ()) -> None:
    """Raises [`NotMathematicsError`](#NotMathematicsError) when `text` holds more than mathematics: quoted text that is not a word given to a function (`welch(x, 'density')` is allowed), an attribute (`x.name`), a construct that binds a name (`BINDING`), or a name such as `open` that is a function of Python or SymPy and not of mathematics. A name in `declared` means what the caller says it means. A whole number of more than `MOST_DIGITS` digits, as `9**9**9` states one, is refused as well, since SymPy would compute it exactly. Text SymPy cannot split into tokens passes, since SymPy refuses it before running anything."""

    def refuse(reason: str):
        raise _refusal(text, reason)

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
    if "^" not in text and "**" not in text:
        return  # without a power, a number has no more digits than the text
    try:
        parts = ast.walk(ast.parse(text.strip().replace("^", "**"), mode="eval"))
    except (SyntaxError, ValueError):
        return
    if any(isinstance(part, ast.BinOp) and _digits(part) > MOST_DIGITS for part in parts):
        refuse(f"it states a whole number of more than {MOST_DIGITS} digits, which would be computed exactly")


_ACTS = re.compile(r"""[^\S ]|[(){}<>'"`;=|$@#\\]""")
"""Every character that quotes, calls, assigns, comments or ends a statement in one of the languages tvbo writes, and every space but the plain one."""


def require_writable(text: str) -> None:
    """Raises [`NotMathematicsError`](#NotMathematicsError) when `text` could act in generated code of any language, between quotes or not. Text without a character that acts (`_ACTS`) is a name, a reference or plain arithmetic, such as `Jansen-Rit 1995`, `observations.fc` or `3/4`, and passes whether or not a language can spell it. Any other must be one mathematical expression on one line. This is stricter than [`require_mathematics`](#require_mathematics), which leaves the rest to SymPy's parser: ``run(`ls`)`` and `system(x)` mean nothing to SymPy but run a command in Julia and C."""
    text = text.rstrip()
    if not _ACTS.search(text):
        return
    require_mathematics(text)
    try:
        called = [node.func for node in ast.walk(ast.parse(text.strip(), mode="eval")) if isinstance(node, ast.Call)]
    except (SyntaxError, ValueError):
        called = [None]
    known = all(isinstance(callee, ast.Name) and callee.id in namespace() for callee in called)
    if not known or re.search(r"#|[^\S ]", text):
        raise _refusal(text, "it is no name either and could act in generated code")


_TOKEN = re.compile(
    r"""(?P<space>[^\S\n\r]+)|(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)|(?P<name>[^\W\d]\w*)|(?P<word>(['"])[A-Za-z_]\w*\5)|(?P<end>[;\n\r])|(?P<mark>\.(?:gt|lt|geq|leq|eq|neq|and|or)\.|[-+*/^%<>=!&~?:.,()\[\]{}]|\|(?!>)|@(?=\s))"""
)
"""What an equation written into generated code may consist of. LEMS writes a comparison as `.gt.`. Whatever else it holds, such as a macro, a comment, a pipe or the composition of two functions, no token matches."""

_CONSTANTS = frozenset("and or not if else in is True False None true false pi e inf nan Inf NaN".split())
"""The bare words of an equation that no record declares: those that join conditions, beside which a second word may stand, and the constants of Python and Julia."""

_COMMANDS = frozenset(
    "run Cmd String string Symbol pipeline read write open include eval ccall system popen fopen exit".split()
)
"""The functions of Julia and C that act or make text, which a record's own function may not be mistaken for where a backend does not define it."""

RESERVED_NAMES = _COMMANDS | vars(builtins).keys()
"""The names Python or Julia defines, which stand for a record's own variable only where the code around an equation binds it."""


def _calls_mathematics(name: str) -> bool:
    """Whether `name` is a function SymPy or Python defines as mathematics. Of Python's classes only the numbers are, since `map` calls what it is given."""
    known = namespace().get(name)
    if name in MATHEMATICAL_FUNCTIONS or known in (int, float):
        return True
    return known is not None and _is_mathematics(name) and vars(builtins).get(name) is not known


def _statements(equation: str) -> Iterator[list[tuple[str, str, int]]]:
    """The statements of `equation`, each as its tokens `(kind, text, depth)`, where `depth` counts the brackets open around a token. A line that breaks inside a bracket goes on in the next, as Python and Julia read it."""
    statement, depth, at = [], 0, 0
    while at < len(equation):
        token = _TOKEN.match(equation, at)
        if token is None:
            raise _refusal(equation, f"it holds {equation[at : at + 20]!r}")
        kind, text, at = token.lastgroup, token[0], token.end()
        depth -= text in tuple(")]}")
        if kind == "end" and depth <= 0:
            yield statement
            statement = []
        elif text == ";":
            statement.append(("mark", ",", depth))
        elif kind not in ("end", "space"):
            statement.append((kind, text, depth))
        depth += text in tuple("([{")
    yield statement


def require_inert(
    equation: str, names: Collection[str] | None = None, functions: Collection[str] = (), as_written: bool = True
) -> None:
    """Raises [`NotMathematicsError`](#NotMathematicsError) when `equation` could act in generated code. It may hold what a backend's own equations hold and SymPy cannot read, such as the assignments of an event (`v = reset; w = w + b`), several lines or an index by name (`u[:P]`).

    A function stands directly before its arguments and nowhere else, and is one of mathematics or of `functions`; a name the equation assigns is never called. The keyword of an argument may be named like a function (`clip(x, max=1)`), since it gives the name no other meaning. A statement assigns one name or one entry of it. `names` are the names the code around the equation defines; any other would be whatever the language defines under it, such as a function. An equation written into the code as it stands (`as_written`) holds no other word but a name an earlier statement assigned, a constant or the name of an index (`:P`); it assigns nothing inside brackets, and one of `RESERVED_NAMES` stands only where it is computed with, never as a whole argument. One a parser reads first may also compute with an undeclared name that is none of those and may give a quoted word as a whole argument, as in `get_window('hann', 16)`; where a function could apply an argument, as the first of several (`mean(f, x)` in Julia) or the value of a keyword (`key=f`), it is given only one of `names`. Without `names` no name is asked for.
    """

    def refuse(reason: str):
        raise _refusal(equation, reason)

    def is_function(name: str) -> bool:
        return _calls_mathematics(name) or (name in functions and name not in RESERVED_NAMES)

    def is_defined(name: str) -> bool:
        return name in _CONSTANTS or name in (names or ()) or name in assigned

    def assignments(texts: list[str]) -> list[int]:
        return [at for at, text in enumerate(texts) if text == "=" and not {texts[at - 1], texts[at + 1]} & set("=<>!")]

    written = as_written and names is not None
    assigned = set()
    statements = [
        (statement, ["", "", *(text for _, text, _ in statement), "", ""])
        for statement in _statements(unicodedata.normalize("NFKC", equation))
    ]
    bound = {texts[at - 1] for _, texts in statements for at in assignments(texts)}
    for statement, texts in statements:
        kinds = ["", "", *(kind for kind, _, _ in statement), "", ""]
        assigns = assignments(texts)
        outer = [at for at in assigns if not statement[at - 2][2]]
        target = [text for _, text, depth in statement[: outer[0] - 2] if not depth] if outer else []
        if outer and (len(outer) > 1 or statement[0][0] != "name" or "".join(target[1:]) not in ("", "[]", *"+-*/")):
            refuse("it assigns more than one name")
        if len(assigns) > len(outer) and (written or any(texts[at - 1] == ":" for at in assigns)):
            refuse("it assigns inside brackets")
        for at, (kind, text, depth) in enumerate(statement, 2):
            before, after = texts[at - 1], texts[at + 1]
            whole = before in ("", "(", ",", "[") and after in ("", ")", ",", "]")
            handed = depth and ((before == "(" and after == ",") or (at - 1 in assigns and after in (")", ",")))
            if kind == "name" and text not in _CONSTANTS and (after == "(" or (after == "." and texts[at + 2] == "(")):
                if not is_function(text) or text in bound:
                    refuse(f"it calls {text!r}, which is no known function")
            elif kind == "name" and at + 1 in assigns:
                if not depth and is_function(text) and text not in (names or ()):
                    refuse(f"it gives the function {text!r} another meaning")
            elif kind == "name" and kinds[at + 1] == "name" and not {text, after} & _CONSTANTS:
                refuse(f"it puts the words {text!r} and {after!r} in a row")
            elif kind == "name" and before == ":" and texts[at - 2] in ("[", ","):
                continue
            elif kind == "name" and (before == "." or not (is_defined(text) or not written and text not in RESERVED_NAMES)):
                refuse(f"it names {text!r}, which nothing declares")
            elif kind == "name" and names is not None and handed and not is_defined(text):
                refuse(f"it hands {text!r} to a function that could apply it, and nothing declares it")
            elif (
                kind == "name"
                and (whole or handed)
                and text not in _CONSTANTS
                and (text in RESERVED_NAMES or written and text[:2] == "__")
            ):
                refuse(f"it hands on {text!r}, which Python or Julia defines")
            elif kind == "word" and not (not written and before in ("(", ",", "=") and after in (")", ",")):
                refuse(f"it holds {text}")
            elif (text == "(" and before in (")", "]", "}", ":")) or (
                text == "!" and after != "=" and before not in ("", *"(,&|=")
            ):
                refuse(f"it calls {before + text!r}, which is no known function")
        assigned.update(target[:1])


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


def mathematical_values(values: Mapping) -> Mapping:
    """`values` as they are, once [`require_mathematics`](#require_mathematics) accepts every string among them. SymPy's `subs` runs a value given as text, so a record's values pass through here on their way into an equation."""
    for text in _texts(list(values.values())):
        require_mathematics(text.replace("\n", ""))
    return values


def parse_expr(s: str, local_dict=None, **options):
    """`sympy.parsing.sympy_parser.parse_expr`, once [`require_mathematics`](#require_mathematics) accepts `s`."""
    require_mathematics(s, {*(local_dict or ()), *(options.get("global_dict") or ())})
    return sympy_parser.parse_expr(s, local_dict=local_dict, **options)


def equation_texts(equation) -> list[tuple]:
    """The texts *equation* states, its right-hand side and those of its conditionals, each as the record that holds it, the slot and the text; none for no equation."""
    if equation is None:
        return []
    return [
        (part, slot, text)
        for part in (equation, *(equation.conditionals or []))
        for slot in ("rhs", "expression", "condition")
        if (text := getattr(part, slot, None))
    ]
