"""Replication targets: what a study declares under ``targets:``, scored into the replication pairs and the scorecard.

A :class:`~tvbo.datamodel.ReplicationTarget` holds the paper's claim, its named quantities (a published side, a reproduced side, or both) and its pass criteria. A target that declares a ``status`` (``out``, ``blocked``) is not scored and reads nothing (:func:`scored`). :func:`write` reads every quantity of the scored targets from the containers the run produced and writes two containers beside the analyses':

* the replication pairs (:data:`tvbo.analysis.replication.ANALYSIS_NAME`): one row per quantity with both sides, in the portfolio contract of :mod:`tvbo.analysis.replication`, checked with :func:`~tvbo.analysis.replication.conforms` before it is written, with the quantities whose containers are missing listed as ``pending``, those with no reproduced side as ``unsourced`` and those a reading cannot be taken of as ``unreadable``, with the reason;
* the scorecard (:data:`SCORECARD_NAME`): one row per target with its status, the first criterion's value, the number of criteria and a detail line, plus the same evaluated on the published side.

A criterion's ``value`` and ``bound`` are read in a fixed grammar (:data:`FUNCTIONS`, arithmetic, ``published(<name>)``) by walking their Python syntax tree, so no text of a declaration reaches an evaluator that could run it. A quantity whose container has not been produced reads as missing, never as an error, so a study part-way through its runs scores what exists. A reading that cannot be read as one number (a container that lacks the output it names, a selection of no value, text) makes its target ``short`` with the reason as its detail, and leaves every other target's verdict standing.
"""

from __future__ import annotations

import ast
import keyword
import operator
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from tvbo.analysis.replication import ANALYSIS_NAME, conforms, pairs_payload
from tvbo.datamodel import Argument, DataRef, Distribution, Equation, Noise
from tvbo.parse.expression import ARRAY_FUNCTIONS, called_names
from tvbo.utils import as_list, noise_sigma

SCORECARD_NAME = "target_scores"
"""The name the scorecard container is written under (``ana-targetscores_result.h5``)."""

CONTAINERS = (ANALYSIS_NAME, SCORECARD_NAME)
"""The two containers the targets write, which no analysis may take the name of."""

NOT_RUN = "not run"
"""The scored status of a target a missing container or a missing criterion leaves undecided."""

PUBLISHED = "published"
"""The call that reads a quantity's published side in a criterion: ``published(<name>)``."""

FUNCTIONS = {
    "abs": np.abs,
    "min": lambda *values: np.min(values),
    "max": lambda *values: np.max(values),
    "sqrt": np.sqrt,
    "log": np.log,
    "log10": np.log10,
    "exp": np.exp,
}
"""The functions a criterion may call, each on numbers; ``min`` and ``max`` take two or more."""

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_GRAMMAR = f"numbers, quantity names, + - * / ** %, unary minus, {PUBLISHED}(<name>) and {', '.join(FUNCTIONS)}"

_OPERATORS = {"lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal, "eq": np.equal}

_REDUCTIONS = {
    "max": np.nanmax,
    "min": np.nanmin,
    "mean": np.nanmean,
    "median": np.nanmedian,
    "std": lambda a: np.nanstd(a, ddof=1),
    "iqr": lambda a: np.subtract(*np.nanpercentile(a, [75, 25])),
}

_FIELD = re.compile(r"\{([A-Za-z_]\w*)(?::([^{}]*))?\}")

MAX_EXPRESSION = 2000
"""The longest criterion expression, in characters, that is read; a longer one is refused before it is parsed."""

MAX_DEPTH = 200
"""The deepest a criterion expression's syntax tree may nest; a deeper one is refused before its names are read, whatever recursion limit the interpreter runs under."""


def _text(value) -> str | None:
    """An enum member or a plain value as its string, None for None."""
    return None if value is None else str(getattr(value, "value", value))


def _is_number(value) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def quantities(targets) -> dict[str, tuple[Any, Any]]:
    """Every quantity of *targets*, a study's ``targets:``, by name, as ``(target, quantity)``, in declaration order."""
    return {str(q.name): (t, q) for t in as_list(targets) for q in as_list(t.quantities)}


def scored(targets) -> list:
    """The targets of *targets*, a study's ``targets:``, that are scored: those that declare no ``status``.

    A target with a declared status reads nothing: no reference its quantities hold is resolved, located or taken as an input anywhere, so what reads one of its quantities, a criterion of a scored target or an analysis, reads only its literal published ``value`` (:func:`_unscored`).
    """
    return [t for t in as_list(targets) if t.status is None]


def _unscored(owners, reproduced=(), published=()) -> list[str]:
    """The quantities a reader names that it may not read, each as a refusal names it: those of a target with a declared status (:func:`scored`) it reads on their reproduced side (*reproduced*) or on a published side that is a reading (*published*). *owners* are the study's quantities by name (:func:`quantities`); a name that is none of them is left to the caller."""
    referenced = {n for n in reproduced if n in owners} | {
        n for n in published if n in owners and getattr(owners[n][1].published, "used", None) is not None
    }
    return [
        f"quantity {n!r} of target {owners[n][0].id}, which declares status {_text(owners[n][0].status)!r}: a quantity of a target with a declared status is read only by its literal published `value`"
        for n in sorted(referenced)
        if owners[n][0].status is not None
    ]


_QUANTITY_TAKES_NONE = ("experiment", "analysis", "cohort", "iri", "output", "sel", "transform", "coordinate", "query")
"""The slots of a reference that reads a quantity (``DataRef.quantity``) it takes none of: the quantity names its number by itself."""


def quantity_problem(ref, declared) -> str | None:
    """Why the reference *ref*, which reads a target quantity (``DataRef.quantity``), cannot be read among *declared*, the study's quantities by name (:func:`quantities`): it declares a slot such a reference takes none of (:data:`_QUANTITY_TAKES_NONE`, ``reconcile: by_label``), or names no quantity, one with no published side, or one of a target with a declared status whose published side is a reading (:func:`scored`); None where it can."""
    from tvbo.data.dataref import reconcile_mode

    name = str(ref.quantity)
    extra = [f"`{s}`" for s in _QUANTITY_TAKES_NONE if getattr(ref, s, None)]
    if reconcile_mode(ref) == "by_label":
        extra.append("`reconcile: by_label`")
    if extra:
        return f"reads quantity {name!r} and declares {', '.join(extra)}; a quantity names its one number by itself"
    if name not in declared:
        return f"reads quantity {name!r}, which is no quantity of the study's targets (have {sorted(declared)})"
    if declared[name][1].published is None:
        return f"reads quantity {name!r}, which has no published side"
    unscored = _unscored(declared, published=[name])
    return f"reads {unscored[0]}" if unscored else None


def quantity_readings(refs, targets) -> list:
    """*refs*, each reference among them to a quantity of a scored target of *targets* (``DataRef.quantity``, :func:`scored`), a study's ``targets:``, followed by the reference its published side reads, so what reads the quantity reads, for its order and its staleness, what that reading reads; a literal published side reads none, and *targets* None follows none."""
    published = {name: q.published for name, (_, q) in quantities(scored(targets)).items()}
    out = []
    for ref in refs:
        name = getattr(ref, "quantity", None)
        reading = getattr(published.get(str(name)), "used", None) if name is not None else None
        out += [ref] if reading is None else [ref, reading]
    return out


def published_quantity(ref, targets):
    """The quantity the reference *ref* reads (``DataRef.quantity``) among *targets*, a study's ``targets:``, which has a published side.

    Raises:
        ValueError: *targets* is None, the reader not being handed the study's targets, or :func:`quantity_problem` finds a problem with *ref*.
    """
    if targets is None:
        raise ValueError(
            f"a reference reads target quantity {ref.quantity!r}, which only an argument of a study's analysis reads, against the study's `targets:`."
        )
    declared = quantities(targets)
    problem = quantity_problem(ref, declared)
    if problem is not None:
        raise ValueError(f"a reference {problem}.")
    return declared[str(ref.quantity)][1]


def published(ref, targets, results_root=None, source_dir=None):
    """The published side of the quantity the reference *ref* reads among *targets* (:func:`published_quantity`), as a 0-d array in the quantity's ``unit``: its literal ``value``, or the one number its reading reads (:func:`side_value`).

    Raises:
        FileNotFoundError: The container its reading reads has not been produced, naming the quantity and the container.
    """
    import xarray as xr

    quantity = published_quantity(ref, targets)
    value = side_value(quantity.published, results_root, source_dir)
    if value is None:
        raise FileNotFoundError(
            f"quantity {ref.quantity!r} reads its published side from {source_name(quantity.published.used)}, which has not been produced."
        )
    return xr.DataArray(value, attrs={"units": str(quantity.unit)} if quantity.unit else {})


def check_quantity_references(study) -> None:
    """Refuse, naming each, a reference of the study's analyses or targets that reads a target quantity (``DataRef.quantity``) where it cannot be read: one of an analysis's arguments that :func:`quantity_problem` finds a problem with, and one a scored target's reading holds (:func:`references`), which would read the targets themselves. Any other reader is not handed the study's targets and refuses such a reference by name when it reads it (:func:`published_quantity`).

    Raises:
        ValueError: Naming every such reference and what holds it.
    """
    from tvbo.data.analysis_io import analysis_name, analysis_refs, study_analyses

    declared = quantities(study.targets)
    problems = [
        f"analysis {analysis_name(a)!r} {problem}"
        for a in study_analyses(study)
        for ref in analysis_refs(a)
        if getattr(ref, "quantity", None) is not None and (problem := quantity_problem(ref, declared)) is not None
    ]
    problems += [
        f"a target's reading reads quantity {ref.quantity!r}; a reading reads a container"
        for ref in references(study)
        if ref.quantity is not None
    ]
    if problems:
        raise ValueError("A reference to a target quantity cannot be read:\n  - " + "\n  - ".join(problems))


def references(study) -> list:
    """Every DataRef the study's scored targets read (:func:`scored`), published and reproduced sides and spreads alike, in declaration order."""
    return [
        side.used
        for _, q in quantities(scored(study.targets)).values()
        for side in (q.published, q.reproduced, q.spread)
        if side is not None and side.used is not None
    ]


def _parse(expression) -> ast.AST:
    """*expression* as the syntax tree of the criterion grammar: a number as a constant, text through :func:`ast.parse`, every node checked by :func:`_names`.

    Raises:
        ValueError: The text is longer than :data:`MAX_EXPRESSION`, is no Python expression, nests deeper than :data:`MAX_DEPTH` or too deeply to be parsed, or holds a construct outside the grammar.
    """
    if _is_number(expression):
        return ast.Constant(float(expression))
    text = str(expression).strip()
    if len(text) > MAX_EXPRESSION:
        raise ValueError(f"an expression of {len(text)} characters is longer than the {MAX_EXPRESSION} a criterion may hold")
    try:
        tree = ast.parse(text, mode="eval").body
    except SyntaxError as error:
        raise ValueError(f"{expression!r} is not an expression ({error.msg}); the criterion grammar is {_GRAMMAR}") from None
    except (RecursionError, MemoryError):
        raise ValueError(f"{text[:40]!r}... nests too deeply to be read") from None
    if _depth(tree) > MAX_DEPTH:
        raise ValueError(
            f"{text[:40]!r}... nests too deeply to be read: deeper than the {MAX_DEPTH} levels a criterion may hold"
        )
    _names(tree)
    return tree


def _depth(tree: ast.AST) -> int:
    """How many levels *tree*'s nodes nest, counted without recursion."""
    deepest, stack = 0, [(tree, 1)]
    while stack:
        node, level = stack.pop()
        deepest = max(deepest, level)
        stack.extend((child, level + 1) for child in ast.iter_child_nodes(node))
    return deepest


def _names(node: ast.AST) -> tuple[set[str], set[str]]:
    """The quantity names *node* reads on the side it is evaluated on, and those it pins to their published side.

    Raises:
        ValueError: *node* holds a construct outside the grammar.
    """
    if isinstance(node, ast.Constant) and _is_number(node.value):
        return set(), set()
    if isinstance(node, ast.Name):
        return {node.id}, set()
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _names(node.operand)
    parts = []
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        parts = [node.left, node.right]
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords and node.args:
        if node.func.id == PUBLISHED and len(node.args) == 1 and isinstance(node.args[0], ast.Name):
            return set(), {node.args[0].id}
        if node.func.id in FUNCTIONS:
            parts = node.args
    if not parts:
        raise ValueError(f"{ast.unparse(node)!r} is outside the criterion grammar: {_GRAMMAR}")
    bare, pinned = set(), set()
    for part in parts:
        b, p = _names(part)
        bare |= b
        pinned |= p
    return bare, pinned


def _evaluate(node: ast.AST, value) -> float:
    """The number *node* states, with ``value(name, pinned)`` giving each quantity it names; *node* is a tree :func:`_parse` returned."""
    if isinstance(node, ast.Constant):
        return np.float64(node.value)
    if isinstance(node, ast.Name):
        return np.float64(value(node.id, False))
    if isinstance(node, ast.UnaryOp):
        return _UNARY[type(node.op)](_evaluate(node.operand, value))
    if isinstance(node, ast.BinOp):
        return _BINARY[type(node.op)](_evaluate(node.left, value), _evaluate(node.right, value))
    if node.func.id == PUBLISHED:
        return np.float64(value(node.args[0].id, True))
    return FUNCTIONS[node.func.id](*(_evaluate(a, value) for a in node.args))


def _label_names(criterion, declared) -> set[str]:
    """The quantity names a criterion's label fills in (``{name}`` or ``{name:.0f}``); braces around anything else are text."""
    return {m.group(1) for m in _FIELD.finditer(str(criterion.label or "")) if m.group(1) in declared}


def _label_problems(criterion, declared) -> list[str]:
    """The fields of a criterion's label whose format spec cannot format a number, which every reading is."""
    problems = []
    for match in _FIELD.finditer(str(criterion.label or "")):
        if match.group(1) in declared and match.group(2):
            try:
                format(0.0, match.group(2))
            except ValueError as error:
                problems.append(f"label field {match.group(0)} does not format a number ({error})")
    return problems


def _reads(criterion, declared) -> tuple[set[str], set[str]]:
    """Every quantity name *criterion* reads on the side it is evaluated on (its value, its bound and its label), and every name it pins to the published side."""
    bare, pinned = _label_names(criterion, declared), set()
    for expression in (criterion.value, criterion.bound):
        b, p = _names(_parse(expression))
        bare |= b
        pinned |= p
    return bare, pinned


def _reference_problems(study, quantity) -> list[str]:
    """Why a quantity's references cannot be read from the study's results: an analysis or an experiment it does not declare, or an analysis that keeps no container."""
    from tvbo.data.analysis_io import analysis_name, is_persisted, study_analyses
    from tvbo.utils.study_checks import undeclared_source

    analyses = {analysis_name(a): a for a in study_analyses(study)}
    problems = []
    for side in (quantity.published, quantity.reproduced, quantity.spread):
        used = getattr(side, "used", None)
        if used is None:
            continue
        found = undeclared_source(study, used)
        if found is None and used.analysis is not None and not is_persisted(analyses[str(used.analysis)]):
            found = f"reads analysis {str(used.analysis)!r}, which keeps no container (`persist: false`)"
        if found is not None:
            problems.append(f"quantity {quantity.name}: {found}")
    return problems


def check(study) -> None:
    """Refuse a malformed ``targets:`` block before anything runs.

    Target ids and quantity names must be unique within the study, and a quantity name must be an identifier that is not a Python keyword. A published side states a literal ``value`` or a reading (``used``) but not both, every reproduced side names its ``used``, and every reference of a scored target (:func:`scored`) names an analysis that keeps its container or an experiment the study declares. A declared ``status`` carries its ``reason``, and its target reads nothing, so what its references name need not exist. Every criterion is in the criterion grammar and no longer than :data:`MAX_EXPRESSION`, every name it reads (in its value, its bound or its label) is a quantity with the side it is read on, and a criterion of a scored target reads a quantity of a target with a declared status only by its literal published ``value``; every format spec of its label formats a number, and an ``eq`` has an integral literal bound. No analysis takes the name of a container the targets write.

    Raises:
        ValueError: Naming every defect found.
    """
    targets = as_list(study.targets)
    problems: list[str] = []
    ids = [str(t.id) for t in targets]
    problems += [f"target id {i!r} is declared more than once" for i in sorted({i for i in ids if ids.count(i) > 1})]
    names = [str(q.name) for t in targets for q in as_list(t.quantities)]
    problems += [f"quantity {n!r} is declared more than once" for n in sorted({n for n in names if names.count(n) > 1})]
    problems += [
        f"quantity {n!r} is a Python keyword; rename it" if keyword.iskeyword(n) else f"quantity {n!r} is not an identifier"
        for n in names
        if keyword.iskeyword(n) or not n.isidentifier()
    ]
    owners, scored_targets = quantities(targets), scored(targets)
    declared = {name: q for name, (_, q) in owners.items()}
    for target in targets:
        is_scored = target in scored_targets
        if not is_scored and not target.reason:
            problems.append(f"target {target.id}: a declared status needs a `reason`")
        for q in as_list(target.quantities):
            published = q.published
            if published is not None and (published.value is None) == (published.used is None):
                problems.append(f"quantity {q.name}: `published` states either a `value` or a `used` reading")
            if q.reproduced is not None and q.reproduced.used is None:
                problems.append(f"quantity {q.name}: `reproduced` needs `used`")
            if q.spread is not None and (q.spread.used is None or q.reproduced is None):
                problems.append(f"quantity {q.name}: `spread` needs `used`, and a `reproduced` side it is the spread of")
            if is_scored:
                problems += _reference_problems(study, q)
        for c in as_list(target.criteria):
            which = f"target {target.id}, criterion {c.label or c.value!r}"
            try:
                bare, pinned = _reads(c, declared)
            except ValueError as error:
                problems.append(f"{which}: {error}")
                continue
            problems += [f"{which}: {p}" for p in _label_problems(c, declared)]
            unknown = sorted((bare | pinned) - set(declared))
            problems += [f"{which}: {n!r} is no quantity of the study" for n in unknown]
            if is_scored:
                problems += [f"{which}: reads {p}" for p in _unscored(owners, reproduced=bare, published=pinned)]
            problems += [
                f"{which}: quantity {n!r} has no reproduced side to read"
                for n in sorted(bare & set(declared))
                if declared[n].reproduced is None
            ]
            problems += [
                f"{which}: quantity {n!r} has no published side to pin"
                for n in sorted(pinned & set(declared))
                if declared[n].published is None
            ]
            if _text(c.op) == "eq" and _is_number(c.bound) and not float(c.bound).is_integer():
                problems.append(f"{which}: `eq` compares counts and flags, and {c.bound} is not integral")
    taken = {str(getattr(a, "name", "")) for a in as_list(getattr(study, "analyses", None))} & set(CONTAINERS)
    problems += [f"analysis {n!r} would be overwritten by the container the targets write; drop it" for n in sorted(taken)]
    if problems:
        raise ValueError("`targets:` is malformed:\n  - " + "\n  - ".join(problems))


def source_name(ref) -> str:
    """How a reference names its container in a detail line: ``ana-<name>``, ``exp-<id>`` or its ``iri``."""
    from tvbo.data.dataref import _source_id_int

    if getattr(ref, "analysis", None) is not None:
        return f"ana-{ref.analysis}"
    if getattr(ref, "experiment", None) is not None:
        return f"exp-{_source_id_int(ref.experiment)}"
    return str(getattr(ref, "iri", None) or getattr(ref, "cohort", None))


def read(reading, results_root, source_dir=None) -> float | None:
    """The one number *reading* states, or None when the container it reads has not been produced.

    The reference resolves as every kept-result reader resolves it (:func:`tvbo.data.dataref.resolve_dataref`), and ``reduce`` collapses the array, ignoring NaN, so a reading whose every value is NaN is NaN; without ``reduce`` the array must hold exactly one value.

    Raises:
        ValueError: The container lacks what the reading names, or the reading selects no value, holds text, or holds several values and declares no ``reduce``.
    """
    from tvbo.data.dataref import resolve_dataref

    where = f"{source_name(reading.used)}:{reading.used.output}"
    try:
        da = resolve_dataref(reading.used, results_root=results_root, source_dir=source_dir, transient=False)
    except FileNotFoundError:
        return None
    except LookupError as error:
        raise ValueError(f"{where}: {error}") from None
    values = np.asarray(getattr(da, "values", da))
    if values.size == 0:
        raise ValueError(f"{where} selects no value")
    if values.dtype.kind in "OSUV":
        raise ValueError(f"{where} holds text ({values.dtype}); a target reads numbers")
    reduce = _text(reading.reduce)
    if reduce is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(_REDUCTIONS[reduce](values.astype(float)))
    if values.size != 1:
        raise ValueError(f"{where} holds {values.size} values; declare a `reduce`")
    return float(values.reshape(()))


def side_value(side, results_root, source_dir=None) -> float | None:
    """The number a quantity's *side* states: a published side's literal ``value``, else what its reading reads (:func:`read`), None where the container it reads has not been produced."""
    value = getattr(side, "value", None)
    return float(value) if value is not None else read(side, results_root, source_dir)


class _Readings:
    """Every quantity's two sides, each read once on first use; a side a quantity does not declare is absent, one whose container is missing is None. ``paired`` are the quantities of the scored targets (:func:`scored`), which the replication pairs read."""

    def __init__(self, study, results_root, source_dir=None):
        self.study = study
        self.quantities = quantities(study.targets)
        self.paired = quantities(scored(study.targets))
        self.results_root, self.source_dir = results_root, source_dir
        self._cache: dict[tuple[str, str], float | None] = {}

    def has(self, name: str, side: str) -> bool:
        return getattr(self.quantities[name][1], side) is not None

    def get(self, name: str, side: str) -> float | None:
        key = (name, side)
        if key not in self._cache:
            side_of = getattr(self.quantities[name][1], side)
            self._cache[key] = side_value(side_of, self.results_root, self.source_dir)
        return self._cache[key]

    def source(self, name: str, side: str) -> str:
        return source_name(getattr(self.quantities[name][1], side).used)


def _evaluate_side(criteria, readings: _Readings, side: str):
    """``(values, bounds, missing)`` of *criteria* on *side*: each criterion's value and bound, None where a reading they or the label need is missing, and the containers missing, those of the values first."""
    values, bounds, missing_values, missing_bounds = [], [], [], []
    for c in criteria:
        for expression, extra, out, missing in (
            (c.value, _label_names(c, readings.quantities), values, missing_values),
            (c.bound, set(), bounds, missing_bounds),
        ):
            tree = _parse(expression)
            bare, pinned = _names(tree)
            needed = [(n, side) for n in sorted(bare | extra)] + [(n, PUBLISHED) for n in sorted(pinned)]
            gone = [readings.source(n, s) for n, s in needed if readings.get(n, s) is None]
            missing += gone
            with np.errstate(all="ignore"):
                out.append(None if gone else _evaluate(tree, lambda n, pin: readings.get(n, PUBLISHED if pin else side)))
    return values, bounds, list(dict.fromkeys(missing_values + missing_bounds))


def _label(criterion, readings: _Readings, side: str) -> str:
    """A criterion's label, with every ``{name}`` of a quantity filled in by its value on *side*, so a label can name the reading a selection chose."""

    def fill(match):
        name, spec = match.group(1), match.group(2) or ""
        return format(readings.get(name, side), spec) if name in readings.quantities else match.group(0)

    return _FIELD.sub(fill, str(criterion.label or criterion.value))


def _finite(value, bound) -> bool:
    return bool(np.isfinite(value) and np.isfinite(bound))


def _held(criterion, value, bound) -> bool:
    """Whether *value* stands in the criterion's relation to *bound*; a NaN or an infinity on either side never holds.

    Raises:
        ValueError: ``eq`` on a side that is not integral.
    """
    op = _text(criterion.op)
    if not _finite(value, bound):
        return False
    if op == "eq" and not (float(value).is_integer() and float(bound).is_integer()):
        raise ValueError(
            f"criterion {criterion.label or criterion.value!r}: `eq` compares counts and flags, and {value} = {bound} is asked"
        )
    return bool(_OPERATORS[op](value, bound))


def _verdict(criteria, readings: _Readings, side: str) -> tuple[str, float, str]:
    """``(status, value, detail)`` of *criteria* on *side*; ``short``, with the reason as its detail, when a reading or a criterion cannot be evaluated, so one target's defect leaves the others' verdicts standing."""
    try:
        values, bounds, missing = _evaluate_side(criteria, readings, side)
        first = values[0] if values and values[0] is not None else np.nan
        if missing:
            return NOT_RUN, first, "no container: " + ", ".join(missing)
        held = [_held(c, v, b) for c, v, b in zip(criteria, values, bounds, strict=True)]
        detail = "; ".join(
            f"{_label(c, readings, side)} = {v:.4g} ({_text(c.op)} {b:.4g}: "
            + ("holds" if ok else "fails" if _finite(v, b) else "non-finite reading")
            + ")"
            for c, v, b, ok in zip(criteria, values, bounds, held, strict=True)
        )
    except ValueError as error:
        return "short", np.nan, f"cannot be scored: {error}"
    return ("met" if all(held) else "short"), first, detail


def _two_sided(criterion, readings: _Readings) -> bool:
    """Whether *criterion* is also evaluated on the published side: it pins no name to a side and every name it reads has a published side."""
    bare, pinned = _reads(criterion, readings.quantities)
    return bool(bare) and not pinned and all(readings.has(n, PUBLISHED) for n in bare)


def _score(study, readings: _Readings) -> list[dict]:
    rows = []
    for target in as_list(study.targets):
        criteria = as_list(target.criteria)
        published_status, published_detail = "", ""
        if target.status is not None:
            status, value, detail = _text(target.status), np.nan, str(target.reason)
        elif not criteria:
            status, value, detail = NOT_RUN, np.nan, "no check declared"
        else:
            status, value, detail = _verdict(criteria, readings, "reproduced")
            sided = [c for c in criteria if _two_sided(c, readings)]
            if sided:
                published_status, _, published_detail = _verdict(sided, readings, PUBLISHED)
        rows.append(
            {
                "target": str(target.id),
                "status": status,
                "value": float(value),
                "n_checks": len(criteria),
                "detail": detail,
                "published_status": published_status,
                "published_detail": published_detail,
            }
        )
    return rows


def score(study, results_root, source_dir=None) -> list[dict]:
    """The scorecard: one row per target, in declaration order.

    ``status`` is the declared one where a target declares it, which reads nothing (:func:`scored`), else ``met`` when every criterion holds on the reproduced side, ``short`` when one fails, reads NaN or an infinity, or cannot be evaluated (a reading that cannot be read as one number, an ``eq`` on a value that is not integral), and ``not run`` while a container a criterion reads is missing or when none is declared. ``value`` is the first criterion's value and ``detail`` states every criterion with its value, bound and verdict. ``published_status`` and ``published_detail`` are the same over the criteria that are evaluated on the published side too, empty where none is or the target declares a status.
    """
    check(study)
    return _score(study, _Readings(study, results_root, source_dir))


_SWEPT_DRAWS = re.compile(r"random_seed$|(^|\.)noise\.|(^|\.)nsig$")
"""The parameter of an exploration axis whose sweep makes the runs random, whatever the base declares."""

_SAMPLERS = frozenset(name for name in ARRAY_FUNCTIONS if name.startswith("sample_"))
"""The functions of an equation that draw random numbers."""


def _draws(node) -> bool:
    """Whether the declaration *node* draws random numbers: a noise with an amplitude, stated or read from elsewhere, a distribution, a seed it sets or passes as an argument, an equation that calls a sampler (:data:`_SAMPLERS`), a sweep over the seed or over the amplitude of a noise, or a part of it that does. A reference only names draws made elsewhere."""
    if isinstance(node, Noise):
        amplitudes = (node.parameters or {}).values()
        return bool(noise_sigma(node)) or any(getattr(amplitude, "used", None) is not None for amplitude in amplitudes)
    if isinstance(node, BaseModel) and not isinstance(node, DataRef):
        written = {slot: getattr(node, slot) for slot in node.model_fields_set}
        seeded = any(written.get(slot) is not None for slot in ("random_seed", "seed"))
        return (
            isinstance(node, Distribution)
            or seeded
            or (isinstance(node, Equation) and not _SAMPLERS.isdisjoint(called_names(str(node.rhs or ""))))
            or _SWEPT_DRAWS.search(str(written.get("parameter"))) is not None
            or any(map(_draws, written.values()))
        )
    if isinstance(node, dict):
        return isinstance(node.get("seed"), Argument) or any(map(_draws, node.values()))
    return isinstance(node, list) and any(map(_draws, node))


def varies_with(study, ref) -> str:
    """What a second run of the study's recipe changes in the number *ref* reads (:data:`tvbo.analysis.replication.VARIES_WITH`), followed through the analyses and experiments it comes from, whose declared parameters (``dynamics.<name>``) are settings: ``machine`` where a recorded computing time is among them, else ``draws`` where one of them draws random numbers, else ``nothing``; empty where that cannot be told, because a source is of another study."""
    from tvbo.data.analysis_io import analysis_name, output_sources, study_analyses
    from tvbo.data.dataref import iri_scope, with_label_references
    from tvbo.run.workflow import of_another_study, reference_experiment

    analyses = {analysis_name(a): a for a in study_analyses(study)}
    experiments = {str(e.id): e for e in as_list(study.experiments)}
    source_file = getattr(study, "_source_file", None)
    pending, read, drawn, untold = with_label_references([ref]), set(), False, False
    while pending:
        ref = pending.pop()
        if of_another_study(ref, source_file):
            untold = True
            continue
        kind, _, scoped = iri_scope(ref.iri)
        name = str(ref.analysis or (scoped if kind == "ana" else ""))
        output, experiment = str(ref.output or ""), reference_experiment(ref, source_file)
        if output.startswith("timing__") or output.endswith("__wall_time"):
            return "machine"
        if output.startswith("dynamics.") or (name, output, experiment) in read:
            continue
        read.add((name, output, experiment))
        if name in analyses:
            parts, refs = output_sources(analyses[name], output, study.targets)
        elif experiment in experiments:
            parts = [experiments[experiment]]
            refs = parts[0].declared_references()
        else:
            continue
        pending += refs
        drawn = drawn or _draws(parts)
    return "draws" if drawn else "" if untold else "nothing"


def _pairs(readings: _Readings) -> tuple[list[dict], list[str], list[str], dict[str, str]]:
    rows, pending, unsourced, unreadable = [], [], [], {}
    for name, (target, q) in readings.paired.items():
        if q.published is None:
            continue
        if q.reproduced is None:
            unsourced.append(name)
            continue
        try:
            published, reproduced = readings.get(name, PUBLISHED), readings.get(name, "reproduced")
            spread = readings.get(name, "spread") if q.spread is not None else None
            if spread is not None and not np.isfinite(spread):
                raise ValueError(f"its `spread` is {spread}, which a single run or runs without a value give")
        except ValueError as error:
            unreadable[name] = str(error)
            continue
        if published is None or reproduced is None or (spread is None and q.spread is not None):
            pending.append(name)
            continue
        rows.append(
            {
                "quantity": name,
                "published": published,
                "reproduced": reproduced,
                "kind": _text(target.kind) or "measured",
                "published_provenance": _text(q.published.provenance),
                "join_sound": q.join_sound is not False,
                "units": q.unit or "",
                "published_source": q.published.locus or "",
                "reproduced_from": f"{readings.source(name, 'reproduced')}:{q.reproduced.used.output}",
                "spread": np.nan if spread is None else spread,
                "varies_with": varies_with(readings.study, q.reproduced.used),
            }
        )
    return rows, pending, unsourced, unreadable


def pairs(study, results_root, source_dir=None) -> tuple[list[dict], list[str], list[str], dict[str, str]]:
    """``(rows, pending, unsourced, unreadable)`` over every quantity with a published side of a scored target (:func:`scored`), in declaration order.

    A quantity with both sides read is a row of the replication pairs (:func:`tvbo.analysis.replication.pairs_payload`), taking its target's ``kind``; one whose container on either side is missing is pending; one with no reproduced side is unsourced; one whose side cannot be read as one number (:func:`read`) is unreadable, with the reason. The four partition those quantities.
    """
    check(study)
    return _pairs(_Readings(study, results_root, source_dir))


def declaration_digest(study) -> str:
    """The digest of the ``targets:`` declaration, recorded in each target container's sidecar and compared by :func:`container_problems`."""
    from tvbo.data.study_manifest import _analysis_fingerprint

    return _analysis_fingerprint(as_list(study.targets))


def container_problems(study, results_root, *, missing: bool = True) -> dict[str, str | None]:
    """The target containers by name, each with what is wrong with it or ``None``: that it was written from another ``targets:`` declaration than the study holds now, by the digest its sidecar records, or, with *missing*, that it was not written; empty for a study that declares no targets."""
    import yaml

    from tvbo.data.dataref import analysis_container_path, sidecar_path

    if not as_list(getattr(study, "targets", None)):
        return {}
    digest = declaration_digest(study)
    problems: dict[str, str | None] = dict.fromkeys(CONTAINERS)
    for name in CONTAINERS:
        path = analysis_container_path(results_root, name)
        if not path.exists():
            if missing:
                problems[name] = f"target container missing (not scored, or its last scoring failed): {path}"
            continue
        sidecar = sidecar_path(path)
        recorded = (yaml.safe_load(sidecar.read_text()) or {}).get("declaration_digest") if sidecar.is_file() else None
        if recorded and recorded != digest:
            problems[name] = "`targets:` changed since its container was written (edited but not re-scored)"
    return problems


def reads_any(study, *, experiments=(), analyses=()) -> bool:
    """Whether a reference of the study's targets reads one of *experiments*, in any spelling, through its ``experiment`` or its ``iri`` (:func:`tvbo.run.workflow.reference_experiment`), or one of *analyses* (names)."""
    from tvbo.data.dataref import experiment_id
    from tvbo.run.workflow import reference_experiment

    wanted = {spelling for e in experiments for spelling in (str(e), experiment_id(e)) if spelling is not None}
    return any(
        (ref.analysis is not None and str(ref.analysis) in set(analyses)) or reference_experiment(ref) in wanted
        for ref in references(study)
    )


def write(study, results_root, source_dir=None, *, compress: bool = True) -> list[Path]:
    """Score *study*'s targets from the containers under *results_root* and write the replication pairs and the scorecard there; returns the two paths.

    Every quantity is read once for both. Each container's sidecar records, as an analysis sidecar does, its name, its outputs, the references it read and the digest of the ``targets:`` declaration (:func:`stale`). The containers a previous scoring wrote are removed first, so a scoring that fails leaves none for a report to read as current, and :func:`stale` names them missing.

    Raises:
        ValueError: ``targets:`` is malformed (:func:`check`), or the pairs container would not conform to the contract.
    """
    import xarray as xr
    import yaml

    from tvbo.data.analysis_io import _ref_record
    from tvbo.data.dataref import analysis_container_path, sidecar_path
    from tvbo.data.experiment_result_io import write_container

    for name in CONTAINERS:
        path = analysis_container_path(results_root, name)
        path.unlink(missing_ok=True)
        sidecar_path(path).unlink(missing_ok=True)
    check(study)
    readings = _Readings(study, results_root, source_dir)
    rows, pending, unsourced, unreadable = _pairs(readings)
    payload = {k: xr.DataArray(v, dims=["pair"]) for k, v in pairs_payload(rows).items()}
    for key, names in (
        ("pending", pending),
        ("unsourced", unsourced),
        ("unreadable", [f"{n}: {r}" for n, r in unreadable.items()]),
    ):
        payload[key] = xr.DataArray(np.array(names, dtype=str), dims=[f"{key}_quantity"])
    lacking = conforms(payload)
    if lacking:
        raise ValueError(f"the replication pairs lack {lacking}")
    scores = _score(study, readings)
    row_dim = f"{SCORECARD_NAME}_row"
    table = {key: xr.DataArray(np.array([r[key] for r in scores]), dims=[row_dim]) for key in scores[0]} if scores else {}
    used = list({yaml.safe_dump(r, sort_keys=True): r for r in map(_ref_record, references(study))}.values())
    record = {"written_from": "targets", "used": used, "declaration_digest": declaration_digest(study)}
    written = []
    for name, data, coords in (
        (ANALYSIS_NAME, payload, None),
        (SCORECARD_NAME, table, {row_dim: [r["target"] for r in scores]}),
    ):
        ds = xr.Dataset({f"observation__{k}": v for k, v in data.items()}, coords=coords)
        path = analysis_container_path(results_root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_container(ds, path, compress)
        sidecar = {"name": name, "outputs": sorted(data), **record}
        sidecar_path(path).write_text(yaml.safe_dump(sidecar, sort_keys=False))
        written.append(path)
    return written
