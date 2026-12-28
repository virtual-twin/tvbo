"""Reads the observer an observation declares, a co-integrated auxiliary ``dynamics``, into symbolic expressions over one vocabulary."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

import sympy as sp

from tvbo.common.ordering import CyclicReads, in_reading_order
from tvbo.generate.backends.tvboptim.literals import get_param_info
from tvbo.generate.backends.tvboptim.stream_statistics import reduction_init_value
from tvbo.generate.printing.verbatim import bind_names
from tvbo.specify.elaboration.observation_axes import OBSERVER_INPUT
from tvbo.specify.elaboration.pipeline import obs_source
from tvbo.specify.equations.expression import parse_eq, states_an_expression
from tvbo.specify.records import as_list, keyed_items, slot_of
from tvbo.specify.sources import param_io

_COMPARISONS = {"greater_equal": (">=", "nanmax"), "less_equal": ("<=", "nanmin")}
"""How each ``direction`` of a surrogate compares with the statistic, and the extremum its family-wise test takes: max-T for a positive test, min-T for a negative one."""


def _members(record: Any, slot: str) -> dict[str, Any]:
    """The members *record* holds in the keyed collection *slot*, by name."""
    return {str(name): member for name, member in keyed_items(slot_of(record, slot), slot)}


def _rhs(owner: Any, slot: str = "equation") -> str | None:
    """The right-hand side of the equation *owner* states in *slot*, or ``None`` where it states none."""
    rhs = slot_of(slot_of(owner, slot), "rhs")
    return None if rhs is None else str(rhs)


def _symbols_of(expr: Any) -> set[str]:
    return {str(symbol) for symbol in expr.free_symbols}


def _refuse_bundle_collisions(name: Any, bundles: dict[str, list[str]], declared: dict[str, list[str]]) -> None:
    """Refuse a bundle output named like another symbol of observation *name*.

    *bundles* maps each bundle parameter to the outputs it binds (:func:`tvbo.specify.sources.param_io.bundle_outputs`), and *declared* each kind of symbol the observer declares, a ``state variable`` or a ``parameter``, to its names. An output that one of those, or another output, also names would leave the rendered update reading whichever binding came last, so it is refused, naming the bundle and the symbol.
    """
    owners = {symbol: f"{kind} {symbol!r}" for kind, names in declared.items() for symbol in names}
    for bundle, outputs in bundles.items():
        for output in outputs:
            if output in owners:
                raise ValueError(
                    f"Observation {name!r}: parameter {bundle!r} binds its producer's output {output!r}, the name of the observer's {owners[output]}; one name binds one symbol."
                )
            owners[output] = f"output {output!r} of parameter {bundle!r}"


class Observer:
    """The observer of one observation, every expression of it parsed against one vocabulary.

    The vocabulary is the observer's states, derived variables, derived parameters and parameters, the observed ``source``, ``dt`` and ``count``; its ``functions`` and the backend's array primitives (``take``, ``sum_axis``, …) are undefined functions the printer lowers. A symbol outside it is refused where it is read.

    A curated observer cannot know which model state a study points it at, so it writes its input as ``OBSERVER_INPUT``, as a curated coupling writes ``x_j``; that name is bound to the source, unless the observer declares a symbol of its own by it.

    Attributes:
        name: The name of the observation.
        source: The state variable it observes.
        states: Its state variables by name.
        variables: Its derived variables by name, computed at every step.
        constants: Its derived parameters by name, computed once.
        bundles: The outputs each parameter with a bundle producer binds in its place.
        parameters: Each named constant as ``{value, shape}`` where the recipe states it, and as ``{lazy: (file, key), shape}`` where it is sourced or produced, so that a large operator never enters the generated source.
    """

    def __init__(self, obs: Any, experiment: Any = None):
        dynamics = slot_of(obs, "dynamics")
        self.name = slot_of(obs, "name")
        self.source = obs_source(obs)
        self.states = _members(dynamics, "state_variables")
        self.variables = _members(dynamics, "derived_variables")
        self.constants = _members(dynamics, "derived_parameters")
        self._recorded = as_list(slot_of(dynamics, "output"))
        self.bundles, self.parameters = self._parameters(dynamics, experiment)
        shadowed = sorted(set(self.parameters) & set(self.states))
        if shadowed:
            raise ValueError(
                f"Observation reduction observer declares {shadowed} as both a state "
                f"variable and a parameter; a symbol must denote one or the other."
            )
        own = {*self.states, *self.parameters, *self.variables, *self.constants}
        self._alias = OBSERVER_INPUT if self.source and OBSERVER_INPUT not in own else None
        self._allowed = own | {name for name in (self.source, self._alias) if name} | {"dt", "count"}
        self._vocabulary: dict[str, Any] = {name: sp.Symbol(name) for name in self._allowed} | {"pi": sp.pi}
        self.functions = {}
        for name, function in _members(dynamics, "functions").items():
            arguments = [str(slot_of(a, "name", a)) for a in as_list(slot_of(function, "arguments"))]
            self._vocabulary[name] = sp.Function(name)
            equation = slot_of(function, "equation")
            body = parse_eq(equation, symbols=arguments) if states_an_expression(equation) else None
            self.functions[name] = {"args": arguments, "expr": body}

    def _parameters(self, dynamics: Any, experiment: Any) -> tuple[dict[str, list[str]], dict[str, Any]]:
        """The bundles and the named constants of the observer.

        A sourced or produced constant is materialised only where an *experiment* is given. Without one the caller only asks whether the observation is reduced as the run goes, which must neither run a producer nor write a file, so its ``lazy`` is ``None``.
        """
        declared = slot_of(dynamics, "parameters") or {}
        members = _members(dynamics, "parameters")
        names, values, shapes = get_param_info(declared)
        bundles = {name: outputs for name in names if (outputs := param_io.bundle_outputs(members[name]))}
        _refuse_bundle_collisions(
            self.name,
            bundles,
            {
                "state variable": list(self.states),
                "derived variable": list(self.variables),
                "derived parameter": list(self.constants),
                "parameter": [name for name in names if name not in bundles],
            },
        )
        source_file = slot_of(experiment, "_source_file")
        source_dir = Path(source_file).parent if source_file else None
        parameters: dict[str, Any] = {}
        for name in names:
            if name in bundles:
                bound = param_io.materialise_bundle(members[name], context=experiment) if experiment is not None else {}
                for output in bundles[name]:
                    parameters[output] = {"lazy": (str(bound[output][0]), output) if bound else None, "shape": None}
            elif name in values:
                parameters[name] = {"value": values[name], "shape": shapes.get(name)}
            elif experiment is None:
                parameters[name] = {"lazy": None, "shape": shapes.get(name)}
            else:
                path, key = param_io.materialise(members[name], source_dir=source_dir, context=experiment)
                parameters[name] = {"lazy": (str(path), key), "shape": shapes.get(name)}
        return bundles, parameters

    def _parse(self, rhs: str, where: str) -> Any:
        """*rhs* as an expression over the vocabulary, the observer input bound to the source."""
        expr = parse_eq(rhs, local_dict=self._vocabulary)
        unknown = _symbols_of(expr) - self._allowed
        if unknown:
            raise ValueError(
                f"Observation reduction {where}: unknown symbol(s) {sorted(unknown)}; "
                f"available are the observer states {list(self.states)}, its parameters "
                f"{list(self.parameters)}, the source {self.source!r}"
                f"{f' (also as {self._alias!r})' if self._alias else ''}, and dt/count."
            )
        return expr.subs(sp.Symbol(self._alias), sp.Symbol(self.source)) if self._alias else expr

    def _text(self, rhs: str) -> str | None:
        """*rhs* as written, the observer input bound to the source, for the printer that keeps the written order of operations; ``None`` when it is not plain Python arithmetic."""
        bound = bind_names(rhs, {self._alias: self.source} if self._alias else {})
        return None if bound is None else bound[0]

    @cached_property
    def updates(self) -> list[dict[str, Any]]:
        """Each state with its ``init``, its ``update`` and, for a sliding window, the ``evict`` that takes the leaving sample out again.

        An accumulator reads itself in its update, so it is written only once every memory state it reads is set; a memory state does not, and is written at every step.
        """
        updates = []
        for name, state in self.states.items():
            rhs = _rhs(state)
            if rhs is None:
                continue
            update = self._parse(rhs, f"state {name!r}")
            leaving = _rhs(state, "evict_equation")
            updates.append(
                {
                    "name": name,
                    "init": reduction_init_value(state),
                    "update": update,
                    "text": self._text(rhs),
                    "evict": None if leaving is None else self._parse(leaving, f"evict of state {name!r}"),
                    "is_accumulator": name in _symbols_of(update),
                }
            )
        return updates

    @cached_property
    def _equations(self) -> dict[str, dict[str, Any]]:
        """Each derived variable that states an equation, by name."""
        return {
            name: {"name": name, "expr": self._parse(rhs, f"derived variable {name!r}"), "text": self._text(rhs)}
            for name, variable in self.variables.items()
            if (rhs := _rhs(variable)) is not None
        }

    @cached_property
    def preamble(self) -> list[dict[str, Any]]:
        """Each derived parameter with its expression over the parameters and ``dt``; one that reads what varies per step is refused."""
        varying = {*self.states, *self.variables, self.source}
        preamble = []
        for name, constant in self.constants.items():
            rhs = _rhs(constant)
            if rhs is None:
                continue
            expr = self._parse(rhs, f"derived parameter {name!r}")
            read = _symbols_of(expr) & varying
            if read:
                raise ValueError(
                    f"Observation reduction derived parameter {name!r} references {sorted(read)}, "
                    "which vary per step; a derived parameter is a constant. Declare it as a "
                    "derived variable instead."
                )
            preamble.append({"name": name, "expr": expr, "text": self._text(rhs)})
        return preamble

    def _statistic_of(self, statistic: str, permuted: str) -> Any:
        """The derived variable *statistic* as an expression of the symbol *permuted*: the variables that depend on it are written out, the others stay symbols of the step."""
        equations = {name: entry["expr"] for name, entry in self._equations.items()}

        def reads_permuted(name: str, seen: frozenset = frozenset()) -> bool:
            read = _symbols_of(equations[name])
            return permuted in read or any(
                reads_permuted(other, seen | {other}) for other in read & equations.keys() if other not in seen
            )

        expr = equations[statistic]
        for _ in equations:
            dependent = {name for name in _symbols_of(expr) & equations.keys() if reads_permuted(name)}
            if not dependent:
                return expr
            expr = expr.subs({sp.Symbol(name): equations[name] for name in dependent})
        raise ValueError(f"surrogate statistic {statistic!r} expansion did not converge (cyclic derived variables?)")

    @cached_property
    def surrogates(self) -> list[dict[str, Any]]:
        """Each permutation test a derived variable declares: the statistic as an expression of the permuted symbol, the table of permutations, and how the surrogate compares.

        The observed value is the statistic the step has already computed, so the statistic is declared before its surrogate. The family-wise extremum follows from the direction of the test and is never stated.
        """
        declared = list(self.variables)
        tests = []
        for name, variable in self.variables.items():
            surrogate = slot_of(variable, "surrogate")
            if surrogate is None:
                continue
            where = f"surrogate on derived variable {name!r}"
            statistic, permuted, table = (str(slot_of(surrogate, slot)) for slot in ("statistic", "permute", "permutations"))
            if statistic not in self._equations:
                raise ValueError(
                    f"{where} names statistic {statistic!r}, "
                    f"which is not a derived variable with an equation ({sorted(self._equations)})."
                )
            if declared.index(statistic) >= declared.index(name):
                raise ValueError(
                    f"{where} names statistic {statistic!r} that is "
                    "declared at or after it; the statistic must be computed before its surrogate — "
                    "declare it earlier in the observer's derived variables."
                )
            if permuted not in self._allowed:
                raise ValueError(
                    f"{where} permutes {permuted!r}, which is "
                    f"not an observer symbol (states {list(self.states)}, parameters {list(self.parameters)}, source "
                    f"{self.source!r})."
                )
            if table not in self.parameters:
                raise ValueError(
                    f"{where} names permutation table {table!r}, "
                    f"which is not an observer parameter ({list(self.parameters)}); declare the fixed "
                    "(n_perm, n) index array as a produced/sourced constant."
                )
            direction = str(slot_of(surrogate, "direction") or "greater_equal")
            if direction not in _COMPARISONS:
                raise ValueError(
                    f"{where} sets direction {direction!r}; expected 'greater_equal' (positive/max-T) or 'less_equal' (negative/min-T)."
                )
            compare, extremum = _COMPARISONS[direction]
            tests.append(
                {
                    "name": name,
                    "expr": self._statistic_of(statistic, permuted),
                    "statistic": statistic,
                    "permute": permuted,
                    "perms": table,
                    "compare": compare,
                    "family_reduce": extremum if slot_of(surrogate, "family_wise") else None,
                }
            )
        return tests

    @cached_property
    def chain(self) -> list[dict[str, Any]]:
        """What the observer computes at every step, each derived variable after those it reads: its expression, or its permutation test under ``surrogate``."""
        tests = {test["name"]: test for test in self.surrogates}
        steps = {
            name: {"name": name, "surrogate": tests[name]} if name in tests else self._equations[name]
            for name in self.variables
            if name in tests or name in self._equations
        }
        reads = {
            name: _symbols_of(step["expr"])
            if "expr" in step
            else {step["surrogate"]["statistic"], *_symbols_of(step["surrogate"]["expr"])}
            for name, step in steps.items()
        }
        try:
            return [steps[name] for name in in_reading_order(reads)]
        except CyclicReads as error:
            raise ValueError(f"Observation reduction has a cyclic derived-variable dependency among {error.names}.") from error

    @cached_property
    def output_name(self) -> str | None:
        """The variable the observer reports: the first ``output``, or the one derived variable marked ``record: true``."""
        recorded = self._recorded or [name for name, variable in self.variables.items() if slot_of(variable, "record")]
        if not self._recorded and len(recorded) > 1:
            raise ValueError(
                f"Observation reduction observer marks {sorted(recorded)} as `record: true`; "
                "an observation has one value, so exactly one derived variable may be recorded."
            )
        return str(recorded[0]) if recorded else None

    def readout(self) -> tuple[Any, str | None]:
        """The expression the observer reports and its text as written: the equation of the variable it names, or the state of that name; ``(None, None)`` where it reports none."""
        name = self.output_name
        if name is None:
            return None, None
        rhs = _rhs(self.variables.get(name))
        return (sp.Symbol(name), None) if rhs is None else (self._parse(rhs, f"output {name!r}"), self._text(rhs))
