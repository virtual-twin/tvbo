"""Replication targets: the claims a study declares under ``targets:``, decided from the containers its run produced.

A :class:`~tvbo.specify.datamodel.ReplicationTarget` holds a claim of the published study, its named quantities (a published side, a reproduced side, or both) and the tests that decide it. A target that declares a ``status`` (``out``, ``blocked``) is not tested and reads nothing (:func:`scored`). :func:`write` reads every quantity of the other targets from the containers the run produced and writes two containers beside the analyses':

* the replication pairs (:data:`tvbo.run.analysis.replication.ANALYSIS_NAME`): one row per quantity with both sides, in the portfolio contract of :mod:`tvbo.run.analysis.replication`, checked with :func:`~tvbo.run.analysis.replication.conforms` before it is written, with the quantities whose containers are missing listed as ``pending``, those with no reproduced side as ``unsourced`` and those a reading cannot be taken of as ``unreadable``, with the reason;
* the verdicts (:data:`SCORECARD_NAME`): one row per target with its verdict, the first test's value, the number of tests and a detail line, plus the same for the published side.

:func:`agreement` sets every printed number beside the reproduced one, which never changes a verdict.

The numbers of a test and the ``bound`` of a criterion are read in a fixed grammar (:data:`FUNCTIONS`, arithmetic, ``published(<name>)``) by walking their Python syntax tree, so no text of a declaration reaches an evaluator that could run it. A quantity whose container has not been produced reads as missing, never as an error, so a study part-way through its runs decides what exists. A reading that cannot be read as one number (a container that lacks the output it names, a selection of no value, text) leaves its target not tested with the reason as its detail, and every other target's verdict standing.
"""

from __future__ import annotations

import ast
import keyword
import operator
import re
from pathlib import Path

import numpy as np

from tvbo.run.analysis.replication import ANALYSIS_NAME, conforms, pairs_payload
from tvbo.run.analysis.variation import traced, varies_with
from tvbo.specify.datamodel import Verdict
from tvbo.specify.records import as_list
from tvbo.specify.sources.quantities import (
    as_text,
    loaded_reading,
    quantities,
    references,
    refused_quantities,
    run_values,
    scored,
    side_value,
    source_name,
)

SCORECARD_NAME = "target_scores"
"""The name the container of the verdicts is written under (``ana-targetscores_result.h5``)."""

CONTAINERS = (ANALYSIS_NAME, SCORECARD_NAME)
"""The two containers the targets write, which no analysis may take the name of."""

REPLICATED, NOT_REPLICATED, INCONCLUSIVE, NOT_TESTED = (v.value.replace("_", " ") for v in Verdict)
"""The verdicts on a claim: every test passed, at least one failed, the tests ran and do not settle it, or what it needs was not run."""

PASSES, FAILS, OPEN = "passes", "fails", "not decided"
"""The outcomes of a test."""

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

_FIELD = re.compile(r"\{([A-Za-z_]\w*)(?::([^{}]*))?\}")

MAX_EXPRESSION = 2000
"""The longest criterion expression, in characters, that is read; a longer one is refused before it is parsed."""

MAX_DEPTH = 200
"""The deepest a criterion expression's syntax tree may nest; a deeper one is refused before its names are read, whatever recursion limit the interpreter runs under."""


TEST_TYPES = ("direction", "threshold", "range", "count")
"""What a test asks of its value (:func:`asked_for`)."""


CONFIDENCE = 0.95
"""The share of new studies whose number falls into the range :func:`agreement` gives, and the level of the bounds a test states."""


def _is_number(value) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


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


def _label_names(test, declared) -> set[str]:
    """The quantity names a test's label fills in (``{name}`` or ``{name:.0f}``); braces around anything else are text."""
    return {m.group(1) for m in _FIELD.finditer(str(test.label or "")) if m.group(1) in declared}


def _label_problems(test, declared) -> list[str]:
    """The fields of a test's label whose format spec cannot format a number, which every reading is."""
    problems = []
    for match in _FIELD.finditer(str(test.label or "")):
        if match.group(1) in declared and match.group(2):
            try:
                format(0.0, match.group(2))
            except ValueError as error:
                problems.append(f"label field {match.group(0)} does not format a number ({error})")
    return problems


def _reads(test, declared) -> tuple[set[str], set[str]]:
    """Every quantity name *test* reads on the side it is evaluated on (its expressions and its label), and every name it pins to the published side."""
    bare, pinned = _label_names(test, declared), set()
    for expression in _expressions(test):
        b, p = _names(_parse(expression))
        bare |= b
        pinned |= p
    return bare, pinned


def _reference_problems(study, quantity) -> list[str]:
    """Why a quantity's references cannot be read from the study's results: an analysis or an experiment it does not declare, or an analysis that keeps no container."""
    from tvbo.specify.elaboration.analyses import analysis_name, is_persisted, study_analyses
    from tvbo.specify.elaboration.references import undeclared_source

    analyses = {analysis_name(a): a for a in study_analyses(study)}
    problems = []
    for side in (quantity.published, quantity.reproduced):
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

    Raises:
        ValueError: Naming every defect found (:func:`problems`).
    """
    if found := problems(study):
        raise ValueError("`targets:` is malformed:\n  - " + "\n  - ".join(found))


class _Readings:
    """Every quantity's two sides, each read once on first use; a side a quantity does not declare is absent, one whose container is missing is None. ``paired`` are the quantities of the scored targets (:func:`scored`), which the replication pairs read."""

    def __init__(self, study, results_root, source_dir=None):
        self.study = study
        self.quantities = quantities(study.targets)
        self.paired = quantities(scored(study.targets))
        self.results_root, self.source_dir = results_root, source_dir
        self._cache: dict[tuple[str, str], float | None] = {}
        self._runs: dict[str, np.ndarray | None] = {}
        self._varies: dict[str, str] = {}

    def has(self, name: str, side: str) -> bool:
        return getattr(self.quantities[name][1], side) is not None

    def get(self, name: str, side: str) -> float | None:
        key = (name, side)
        if key not in self._cache:
            side_of = getattr(self.quantities[name][1], side)
            if side == "reproduced" and side_of.over is not None:
                runs = self.runs(name)
                self._cache[key] = None if runs is None else float(np.mean(runs))
            else:
                self._cache[key] = side_value(side_of, self.results_root, self.source_dir)
        return self._cache[key]

    def runs(self, name: str) -> np.ndarray | None:
        """The value of each run behind the reproduced side of a quantity that declares ``over``, None where its container is missing."""
        if name not in self._runs:
            reading = self.quantities[name][1].reproduced
            loaded = loaded_reading(reading, self.results_root, self.source_dir)
            self._runs[name] = None if loaded is None else run_values(loaded[0], reading, loaded[1])
        return self._runs[name]

    def varies(self, name: str) -> str:
        """What a second run changes in the reproduced side of a quantity (:func:`varies_with`)."""
        if name not in self._varies:
            self._varies[name] = varies_with(self.study, self.quantities[name][1].reproduced.used)
        return self._varies[name]

    def source(self, name: str, side: str) -> str:
        return source_name(getattr(self.quantities[name][1], side).used)


def _label(test, readings: _Readings, side: str) -> str:
    """A test's label, with every ``{name}`` of a quantity filled in by its value on *side*, so a label can name the reading a selection chose."""

    def fill(match):
        name, spec = match.group(1), match.group(2) or ""
        return format(readings.get(name, side), spec) if name in readings.quantities else match.group(0)

    return _FIELD.sub(fill, str(test.label or test.value))


def _verdict(results: list[dict], unsettled=()) -> tuple[str, float, str]:
    """``(verdict, value, detail)`` of a claim from the *results* of its tests (:func:`_outcome`) and the divergences that leave it open (*unsettled*, :func:`unsettling`): the value is the first test's."""
    if not results:
        return NOT_TESTED, np.nan, "no test declared"
    outcomes = {r["outcome"] for r in results}
    if FAILS in outcomes and not unsettled:
        verdict = NOT_REPLICATED
    elif not all(np.isfinite(r["value"]) for r in results):
        verdict = NOT_TESTED
    elif OPEN in outcomes or unsettled:
        verdict = INCONCLUSIVE
    else:
        verdict = REPLICATED
    details = [*(r["detail"] for r in results), *(f"open: {d.label} ({d.id})" for d in unsettled)]
    return verdict, results[0]["value"], "; ".join(details)


def _two_sided(test, readings: _Readings) -> bool:
    """Whether *test* is also evaluated on the published side: it has no interval, pins no name to a side, and every name it reads has a published side."""
    bare, pinned = _reads(test, readings.quantities)
    return test.lower is None and bool(bare) and not pinned and all(readings.has(n, PUBLISHED) for n in bare)


def _score(study, readings: _Readings) -> list[dict]:
    rows = []
    for target in as_list(study.targets):
        tests = as_list(target.tests)
        results, published_status, published_detail = [], "", ""
        if target.status is not None:
            status, value, detail = NOT_TESTED, np.nan, str(target.reason)
        else:
            results = [_outcome(t, readings, "reproduced") for t in tests]
            status, value, detail = _verdict(results, unsettling(study, target))
            sided = [_outcome(t, readings, PUBLISHED) for t in tests if _two_sided(t, readings)]
            if sided:
                published_status, _, published_detail = _verdict(sided)
        rows.append(
            {
                "target": str(target.id),
                "status": status,
                "value": float(value),
                "n_checks": len(tests),
                "detail": detail,
                "published_status": published_status,
                "published_detail": published_detail,
                "tests": results,
            }
        )
    return rows


def score(study, results_root, source_dir=None) -> list[dict]:
    """The verdicts: one row per target, in declaration order.

    ``status`` is :data:`REPLICATED` when every test passes on the reproduced side and :data:`NOT_REPLICATED` when one fails. It is :data:`NOT_TESTED` where a number is missing: the target declares no test or a ``status`` (:func:`scored`), a container a test reads does not exist, or a test cannot be evaluated or gives no finite number. It is :data:`INCONCLUSIVE` where every test gave a number and the claim is still not settled: a test's interval contains a bound, or an open divergence could change the verdict (:func:`unsettling`), whatever the tests give. ``tests`` holds what each test gives, ``value`` is the first test's value and ``detail`` states every test with its value, its criteria and its outcome. ``published_status`` and ``published_detail`` are the same over the tests that are evaluated on the published side too, empty where none is or the target declares a status.
    """
    check(study)
    return _score(study, _Readings(study, results_root, source_dir))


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
            if published is None or reproduced is None:
                pending.append(name)
                continue
            runs = readings.runs(name) if q.reproduced.over is not None else None
            if runs is not None and runs.size < 2:
                raise ValueError(f"it is a single run along {str(q.reproduced.over)!r}, which has no spread")
        except ValueError as error:
            unreadable[name] = str(error)
            continue
        rows.append(
            {
                "quantity": name,
                "published": published,
                "reproduced": reproduced,
                "kind": as_text(target.kind) or "measured",
                "published_provenance": as_text(q.published.provenance),
                "join_sound": q.join_sound is not False,
                "units": q.unit or "",
                "published_source": q.published.locus or "",
                "reproduced_from": f"{readings.source(name, 'reproduced')}:{q.reproduced.used.output}",
                "spread": np.nan if runs is None else float(runs.std(ddof=1)),
                "varies_with": readings.varies(name),
            }
        )
    return rows, pending, unsourced, unreadable


def pairs(study, results_root, source_dir=None) -> tuple[list[dict], list[str], list[str], dict[str, str]]:
    """``(rows, pending, unsourced, unreadable)`` over every quantity with a published side of a scored target (:func:`scored`), in declaration order.

    A quantity with both sides read is a row of the replication pairs (:func:`tvbo.run.analysis.replication.pairs_payload`), taking its target's ``kind``; one whose container on either side is missing is pending; one with no reproduced side is unsourced; one whose side cannot be read as one number (:func:`read`) is unreadable, with the reason. The four partition those quantities.
    """
    check(study)
    return _pairs(_Readings(study, results_root, source_dir))


def declaration_digest(study) -> str:
    """The digest of the ``targets:`` declaration, recorded in each target container's sidecar and compared by :func:`container_problems`."""
    from tvbo.run.study.manifest import analysis_fingerprint

    return analysis_fingerprint(as_list(study.targets))


def container_problems(study, results_root, *, missing: bool = True) -> dict[str, str | None]:
    """The target containers by name, each with what is wrong with it or ``None``: that it was written from another ``targets:`` declaration than the study holds now, by the digest its sidecar records, or, with *missing*, that it was not written; empty for a study that declares no targets."""
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.result_records import sidecar_path
    from tvbo.specify.sources.yaml_loader import read_recorded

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
        recorded = (read_recorded(sidecar) or {}).get("declaration_digest") if sidecar.is_file() else None
        if recorded and recorded != digest:
            problems[name] = "`targets:` changed since its container was written (edited but not re-scored)"
    return problems


def reads_any(study, *, experiments=(), analyses=()) -> bool:
    """Whether a reference of the study's targets reads one of *experiments*, in any spelling, through its ``experiment`` or its ``iri`` (:func:`tvbo.specify.elaboration.references.reference_experiment`), or one of *analyses* (names)."""
    from tvbo.specify.elaboration.references import reference_experiment
    from tvbo.specify.sources.references import experiment_id

    wanted = {spelling for e in experiments for spelling in (str(e), experiment_id(e)) if spelling is not None}
    return any(
        (ref.analysis is not None and str(ref.analysis) in set(analyses)) or reference_experiment(ref) in wanted
        for ref in references(study)
    )


def write(study, results_root, source_dir=None, *, compress: bool = True) -> list[Path]:
    """Score *study*'s targets from the containers under *results_root* and write the replication pairs and the verdicts there; returns the two paths.

    Every quantity is read once for both. Each container's sidecar records, as an analysis sidecar does, its name, its outputs, the references it read and the digest of the ``targets:`` declaration (:func:`stale`). The containers a previous scoring wrote are removed first, so a scoring that fails leaves none for a report to read as current, and :func:`stale` names them missing.

    Raises:
        ValueError: ``targets:`` is malformed (:func:`check`), or the pairs container would not conform to the contract.
    """
    import xarray as xr
    import yaml

    from tvbo.run.analysis.record import ref_record
    from tvbo.run.results.io import write_container
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.result_records import sidecar_path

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
    columns = [key for key in scores[0] if key != "tests"] if scores else []
    table = {key: xr.DataArray(np.array([r[key] for r in scores]), dims=[row_dim]) for key in columns}
    used = list({yaml.safe_dump(r, sort_keys=True): r for r in map(ref_record, references(study))}.values())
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


def _expressions(test) -> list:
    """The expressions *test* states: its value, its interval where it has one, and the bound of each of its criteria."""
    interval = [e for e in (test.lower, test.upper) if e is not None]
    return [test.value, *interval, *(c.bound for c in as_list(test.criteria))]


def asked_for(test) -> str:
    """What *test* asks, by its criteria: a ``direction`` where the value has to lie on one side of zero, a ``threshold`` where it has to lie on one side of another bound, a ``range`` where it has bounds on both sides, a ``count`` where it has to equal a number."""
    operators = {as_text(c.op)[0] for c in as_list(test.criteria)}
    if "e" in operators:
        return "count"
    if len(operators) > 1:
        return "range"
    return "direction" if all(_is_number(c.bound) and float(c.bound) == 0 for c in as_list(test.criteria)) else "threshold"


def problems(study) -> list[str]:
    """What is malformed in a study's ``targets:`` block, one line for each defect.

    Ids of targets, divergences and findings and names of quantities must be unique within the study, every id a target or a finding names must be declared, a target elaborates one that elaborates none itself and leaves the theme to it, and a quantity name must be an identifier that is not a Python keyword. A published side states a literal ``value`` or a reading (``used``) but not both, every reproduced side names its ``used``, a reading states ``reduce`` or ``over`` but not both, and every reference of a scored target (:func:`scored`) names an analysis that keeps its container or an experiment the study declares. A declared ``status`` carries its ``reason``, and its target reads nothing, so what its references name need not exist. Every test states a criterion, and ``lower`` and ``upper`` together or not at all. Every expression is in the grammar and no longer than :data:`MAX_EXPRESSION`, every name it reads is a quantity with the side it is read on, and a test of a scored target reads a quantity of a target with a declared status only by its literal published ``value``; every format spec of its label formats a number, and an ``eq`` has an integral literal bound and no interval. No analysis takes the name of a container the targets write.
    """
    targets = as_list(study.targets)
    problems: list[str] = []
    divergences, findings = as_list(getattr(study, "divergences", None)), as_list(getattr(study, "original_findings", None))
    known = {}
    for kind, entries in (("target", targets), ("divergence", divergences), ("finding", findings)):
        ids = [str(e.id) for e in entries]
        known[kind] = set(ids)
        problems += [f"{kind} id {i!r} is declared more than once" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for holder, entry, named, kind in (
        *(("target", t, t.divergences, "divergence") for t in targets),
        *(("finding", f, f.targets, "target") for f in findings),
    ):
        problems += [
            f"{holder} {entry.id}: no {kind} is declared as {i!r}" for i in as_list(named) if str(i) not in known[kind]
        ]
    main = {str(t.id) for t in targets if not t.elaborates}
    for t in targets:
        if t.elaborates and str(t.elaborates) not in main:
            problems.append(
                f"target {t.id}: elaborates {t.elaborates}, which is no target of the study that elaborates none itself"
            )
        if t.elaborates and t.theme:
            problems.append(f"target {t.id}: states a theme, which is that of the target {t.elaborates} it elaborates")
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
            if any(getattr(side, "over", None) and side.reduce is not None for side in (published, q.reproduced)):
                problems.append(f"quantity {q.name}: a reading states `reduce` or `over`, not both")
            if is_scored:
                problems += _reference_problems(study, q)
        for test in as_list(target.tests):
            which = f"target {target.id}, test {test.label or test.value!r}"
            if not as_list(test.criteria):
                problems.append(f"{which}: states no criterion")
            if (test.lower is None) != (test.upper is None):
                problems.append(f"{which}: states `lower` and `upper` together or neither")
            try:
                bare, pinned = _reads(test, declared)
            except ValueError as error:
                problems.append(f"{which}: {error}")
                continue
            problems += [f"{which}: {p}" for p in _label_problems(test, declared)]
            unknown = sorted((bare | pinned) - set(declared))
            problems += [f"{which}: {n!r} is no quantity of the study" for n in unknown]
            if is_scored:
                problems += [f"{which}: reads {p}" for p in refused_quantities(owners, reproduced=bare, published=pinned)]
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
            for c in as_list(test.criteria):
                if as_text(c.op) == "eq" and test.lower is not None:
                    problems.append(f"{which}: `eq` compares counts and flags, which have no interval")
                if as_text(c.op) == "eq" and _is_number(c.bound) and not float(c.bound).is_integer():
                    problems.append(f"{which}: `eq` compares counts and flags, and {c.bound} is not integral")
    taken = {str(getattr(a, "name", "")) for a in as_list(getattr(study, "analyses", None))} & set(CONTAINERS)
    problems += [f"analysis {n!r} would be overwritten by the container the targets write; drop it" for n in sorted(taken)]
    return problems


def _numbers(test, readings: _Readings, side: str):
    """``(numbers, missing)`` of *test* on *side*: the number of each of its expressions in the order of :func:`_expressions`, and the containers missing for them or for its label; no numbers while one is missing."""
    trees = [_parse(e) for e in _expressions(test)]
    needed = [(n, side) for n in sorted(_label_names(test, readings.quantities))]
    for tree in trees:
        bare, pinned = _names(tree)
        needed += [(n, side) for n in sorted(bare)] + [(n, PUBLISHED) for n in sorted(pinned)]
    missing = list(dict.fromkeys(readings.source(n, s) for n, s in needed if readings.get(n, s) is None))
    if missing:
        return [], missing
    with np.errstate(all="ignore"):
        return [float(_evaluate(t, lambda n, pin: readings.get(n, PUBLISHED if pin else side))) for t in trees], []


def _met(op: str, low: float, high: float, bound: float) -> bool | None:
    """Whether every value from *low* to *high* stands in the relation *op* to *bound*: True, False where none does, None where some do or a number is not finite.

    Raises:
        ValueError: ``eq`` on a side that is not integral.
    """
    if not np.isfinite([low, high, bound]).all():
        return None
    if op == "eq" and not (low.is_integer() and bound.is_integer()):
        raise ValueError(f"`eq` compares counts and flags, and {low} = {bound} is asked")
    ends = {bool(_OPERATORS[op](low, bound)), bool(_OPERATORS[op](high, bound))}
    return ends.pop() if len(ends) == 1 else None


def _drawn(readings: _Readings, name: str) -> bool:
    """Whether the reproduced side of the quantity *name* rests on random draws (:func:`varies_with`)."""
    return readings.has(name, "reproduced") and readings.varies(name) == "draws"


def _outcome(test, readings: _Readings, side: str) -> dict:
    """What *test* gives on *side*: its ``outcome`` (passes, fails, not decided), ``value`` (NaN where a number of the test is not finite and leaves it open), ``lower`` and ``upper`` (NaN where it has none), its ``label`` and a ``detail`` line; ``drawn`` where the value rests on random draws and the test states no bounds for it; not decided, with the reason as its detail, while a container is missing or where a reading or a criterion cannot be evaluated."""
    out = {
        "label": str(test.label or test.value),
        "outcome": OPEN,
        "value": np.nan,
        "lower": np.nan,
        "upper": np.nan,
        "bounds": [],
        "drawn": False,
    }
    try:
        numbers, missing = _numbers(test, readings, side)
        if missing:
            return out | {"detail": "no container: " + ", ".join(missing), "missing": missing}
        value, *bounds = numbers
        lower = upper = np.nan
        low = high = value
        if test.lower is not None:
            lower, upper, *bounds = bounds
            low, high = lower, upper
        if low > high:
            raise ValueError(f"its interval runs from {low:.4g} down to {high:.4g}")
        criteria = as_list(test.criteria)
        held = [_met(as_text(c.op), low, high, b) for c, b in zip(criteria, bounds, strict=True)]
        label = _label(test, readings, side)
    except ValueError as error:
        return out | {"detail": f"cannot be evaluated: {error}"}
    outcome = FAILS if False in held else OPEN if None in held else PASSES
    interval = f" ({lower:.4g} to {upper:.4g})" if test.lower is not None else ""
    asked = ", ".join(f"{as_text(c.op)} {b:.4g}" for c, b in zip(criteria, bounds, strict=True))
    settled = outcome == FAILS or bool(np.isfinite([value, low, high, *bounds]).all())
    said = outcome if settled else "non-finite reading"
    detail = f"{label} = {value:.4g}{interval} [{asked}]: {said}"
    return {
        "label": label,
        "outcome": outcome,
        "value": value if settled else np.nan,
        "lower": lower,
        "upper": upper,
        "detail": detail,
        "bounds": bounds,
        "drawn": test.lower is None and any(_drawn(readings, name) for name in _names(_parse(test.value))[0]),
    }


def unsettling(study, target) -> list:
    """The divergences *target* names that leave its verdict open: their effect reaches a verdict and nothing settles them yet, so the premise that the setup agrees with the described one does not hold for the claim."""
    named = {str(i) for i in as_list(target.divergences)}
    return [
        d
        for d in as_list(study.divergences)
        if str(d.id) in named and as_text(d.effect) == "verdict" and as_text(d.outcome) == "open"
    ]


def prediction_range(runs, averaged: int, confidence: float = CONFIDENCE) -> tuple[float, float]:
    """The range in which the mean of *averaged* new runs falls with probability *confidence*, from *runs*, the values of independent runs of one setup: the two-sided prediction interval of a normal sample, which widens with the spread of the runs and with either number being small.

    Raises:
        ValueError: Fewer than two runs, whose spread is unknown.
    """
    from scipy import stats

    runs = np.asarray(runs, dtype=float)
    if runs.size < 2:
        raise ValueError(f"{runs.size} run gives no spread to predict another from")
    half = stats.t.ppf((1 + confidence) / 2, runs.size - 1) * runs.std(ddof=1) * np.sqrt(1 / runs.size + 1 / averaged)
    return float(runs.mean() - half), float(runs.mean() + half)


def printed_uncertainty(published) -> float:
    """How far a printed number may lie from the one its authors computed: the declared ``uncertainty``, else half a unit of the last digit of its literal ``value``, of the ones for a whole number, else zero for a number read from released data."""
    from decimal import Decimal

    if published.uncertainty is not None:
        return float(published.uncertainty)
    if published.value is None:
        return 0.0
    return 0.5 * 10.0 ** min(0, Decimal(repr(float(published.value))).normalize().as_tuple().exponent)


def evaluate(study, results_root, source_dir=None) -> tuple[list[dict], tuple, list[dict]]:
    """What a report needs of the targets from one reading of every quantity: the verdicts (:func:`score`), the pairs (:func:`pairs`) and the printed numbers beside ours (:func:`agreement`)."""
    check(study)
    readings = _Readings(study, results_root, source_dir)
    paired = _pairs(readings)
    return _score(study, readings), paired, _agreement(readings, paired[0])


def agreement(study, results_root, source_dir=None) -> list[dict]:
    """Every printed number of a scored target beside the reproduced one, in declaration order: ``quantity``, ``target``, ``published``, ``reproduced``, ``low`` and ``high``, the range the printed number is expected in, and ``inside``, whether it lies there.

    The range is the :func:`prediction_range` of the reproduced runs for as many runs as the printed number averages (``over``, ``runs``), and the reproduced number itself for one without chance; either way the printed number may lie outside it by its :func:`printed_uncertainty`. ``low`` and ``high`` are NaN and ``inside`` None for a number that is random, or not known to be without chance (:func:`varies_with`), without both ``over`` and ``runs``, which has no range, and where either number is not finite. A quantity that cannot be read is left out, as :func:`pairs` lists it.
    """
    return evaluate(study, results_root, source_dir)[2]


def _agreement(readings: _Readings, paired: list[dict]) -> list[dict]:
    rows = []
    for row in paired:
        target, q = readings.paired[row["quantity"]]
        ours, averaged = q.reproduced, q.published.runs
        low = high = row["reproduced"]
        if (ours.over is None) != (averaged is None) or (ours.over is None and row["varies_with"] != "nothing"):
            low = high = np.nan
        elif averaged is not None:
            low, high = prediction_range(readings.runs(row["quantity"]), averaged)
        margin, known = printed_uncertainty(q.published), np.isfinite([low, row["published"]]).all()
        rows.append(
            {
                "quantity": row["quantity"],
                "target": str(target.id),
                "published": row["published"],
                "reproduced": row["reproduced"],
                "low": low,
                "high": high,
                "inside": bool(low - margin <= row["published"] <= high + margin) if known else None,
            }
        )
    return rows


def tested_experiments(study) -> dict[str, list[str]]:
    """The ids of the experiments behind the tests of each scored target, by target id, in the order the study declares the experiments: every one the reproduced numbers its tests read are computed from."""
    order = [str(e.id) for e in as_list(study.experiments)]
    declared, found = quantities(study.targets), {}
    for target in as_list(study.targets):
        names = set().union(*(_reads(t, declared)[0] for t in as_list(target.tests))) if target.status is None else set()
        refs = [declared[n][1].reproduced.used for n in names if n in declared and declared[n][1].reproduced is not None]
        read = {name for kind, name, _ in traced(study, refs) if kind in ("experiment", "solved")}
        found[str(target.id)] = [i for i in order if i in read]
    return found
