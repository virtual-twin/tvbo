"""The observations a tvboptim program computes from other observations: the calls of a pipeline, or one equation."""

from __future__ import annotations

from typing import Any, NamedTuple

from tvbo.generate.backends.tvboptim.equations import (
    derived_equation_sample_period,
    equation_stage_bindings,
    per_node_equation_stage,
    refuse_argument_expression,
    refuse_unbound_equation_names,
)
from tvbo.generate.backends.tvboptim.graph import edge_const, node_const, node_label, used_const
from tvbo.generate.backends.tvboptim.literals import literal_code, observed_code
from tvbo.generate.backends.tvboptim.losses import toposort_observations
from tvbo.generate.backends.tvboptim.streaming_reducers import is_windowed_reducer
from tvbo.specify.elaboration.connections import edge_label
from tvbo.specify.elaboration.observation_axes import called_name
from tvbo.specify.elaboration.observations import canonical_observation_ref
from tvbo.specify.elaboration.pipeline import SOURCE_ARG_NAMES, spells_literal, step_identity, step_output_names
from tvbo.specify.records import as_list


def derived_observations(known) -> dict[str, Any]:
    """The derived observations in the order the program computes them, each after every one it reads.

    Each has its ``name`` and the observations it reads (``sources``). One computed by calls has ``calls``, each what it assigns and the call, and the local that holds the ``value``. One computed by an equation has the ``locals`` it reads, each a name and what it stands for, its ``code``, the ``read`` observations and names the code computes on, and whether it is evaluated once per node (``per_node``) or is a windowed correlation (``skip_t``, the samples it drops, else None). One that reads no other observation is left out, since nothing in the run gives it a value.
    """
    names = toposort_observations(
        sorted(known.derived_observation_names), known.derived_observations_dict, known.all_observations
    )
    resolved = [_derived(name, known) for name in names]
    return {"derived_observations": [derived for derived in resolved if derived["sources"] and len(derived) > 2]}


def _derived(name: str, known) -> dict[str, Any]:
    """The derived observation *name* as :func:`derived_observations` describes it; its name and sources alone where it states no computation."""
    observation = known.derived_observations_dict[name]
    read = [str(getattr(source, "name", None) or source) for source in as_list(observation.source)]
    sources = [source for source in read if source in known.all_observations]
    node_arrays = {
        node_label(source): node_const(node_label(source)) for source in read if source not in sources and node_label(source)
    }
    stages = list(observation.pipeline or [])
    laid = known.observation_axes.laid.get(name) or [None] * len(stages)
    derived = {"name": name, "sources": sources}
    names = _Names(name, {*sources, *known.observation_names, *known.derived_observation_names}, {}, known.all_observations)
    calls: list[tuple[str, str]] = []
    value = None
    for index, stage in enumerate(stages):
        call = _called(stage)
        per_node = per_node_equation_stage(name, stage, node_arrays, call)
        if call is None:
            equation = getattr(stage, "equation", None)
            if equation is None:
                break
            if len(stages) > 1:
                raise ValueError(
                    f"observation {name!r}: an `equation` stage is rendered inline as the observation's whole value, so it must be the pipeline's only stage; "
                    f"the other {len(stages) - 1} stage(s) would be dropped without a word. Split it into two observations, the second sourcing the first."
                )
            return derived | _by_equation(names, observation, sources, node_arrays, per_node, laid[0], known)
        arguments = names.arguments(stage)
        if not names.give_input(stage):
            arguments = ([observed_code(f"obs.{source}") for source in sources] if index == 0 else [value]) + arguments
        call = called_name(laid[index], call, name, index)
        # A correlation over a window of under two samples is undefined, which the guard answers with NaN.
        call = f"_windowed_corr({call}, " if is_windowed_reducer(step_identity(stage)) else f"{call}("
        outputs = step_output_names(stage.output, f"s{index}")
        names.stages.update({output: f"_d_{name}_{output}" for output in outputs})
        value = names.stages[outputs[0]]
        calls.append((", ".join(names.stages[output] for output in outputs), f"{call}{', '.join(arguments)})"))
    return derived | {"calls": calls, "value": value} if calls else derived


def _called(stage) -> str | None:
    """What *stage* calls: its library callable, else the experiment's function it names, which every backend renders alike."""
    call = getattr(stage, "callable", None)
    if call and call.module and (call.name or call.qualname):
        return f"{call.module}.{call.name or call.qualname}"
    function = getattr(stage, "function", None)
    return None if function is None else str(getattr(function, "name", function))


class _Names(NamedTuple):
    """The names a stage of the derived observation *of* binds: the *observed* observations and the outputs of the *stages* before it, each with the local that holds it."""

    of: str
    observed: set[str]
    stages: dict[str, str]
    observations: dict[str, Any]

    def canonical(self, value) -> str:
        return str(canonical_observation_ref(value, self.observations))

    @property
    def known(self) -> set[str]:
        return {*self.stages, *self.observed}

    def give_input(self, stage) -> bool:
        """Whether the arguments of *stage* give its input and not only its settings: one names an observation or an earlier output, or has the name an input conventionally has."""
        return any(
            str(name) in SOURCE_ARG_NAMES or self.canonical(argument.value).partition(".")[0] in self.known
            for name, argument in (stage.arguments or {}).items()
            if argument.value is not None or argument.used is not None
        )

    def arguments(self, stage) -> list[str]:
        """The emitted arguments *stage* states, each by the name the called function gives it."""
        return [
            f"{name}={used_const(argument.used) if argument.value is None else self.bound(name, argument.value)}"
            for name, argument in (stage.arguments or {}).items()
            if argument.value is not None or argument.used is not None
        ]

    def bound(self, name: str, value) -> str:
        """The emitted value of the argument *name*: a literal, an earlier output or an observation, whole or one named output of it, or a matrix or node array of the network; any other text as written."""
        if spells_literal(value):
            return literal_code(value)
        text = self.canonical(value)
        held, _, output = text.partition(".")
        if text in self.stages:
            return self.stages[text]
        if text in self.observed:
            return observed_code(f"obs.{text}")
        if held == "network" and edge_label(text):
            return edge_const(edge_label(text))
        if held == "network" and node_label(text):
            return node_const(node_label(text))
        if output and held in self.stages:
            return f"{self.stages[held]}.{output}"
        if output and held in self.observed:
            return observed_code(f"obs.{held}", output)
        refuse_argument_expression(f"Observation {self.of!r}", name, text, self.known)
        return f"'{text}'"


def _by_equation(names: _Names, observation, sources, node_arrays, per_node, laid, known) -> dict[str, Any]:
    """The observation as the one equation of its pipeline, over its sources by name."""
    stage = observation.pipeline[0]
    sample_period = derived_equation_sample_period(observation, known.all_observations, known.dt)
    equation, expression, constants, bound = equation_stage_bindings(
        names.of,
        stage,
        sources,
        names.canonical,
        {} if sample_period is None else {"dt": sample_period},
        known.user_functions,
        node_arrays,
    )
    dims = {source: known.computed_dims.get(source) for source in sources}
    dims |= {name: dims[source] for name, source in bound.items()}
    try:
        refuse_unbound_equation_names(
            expression, {*sources, *node_arrays, *constants, *bound}, {**dict.fromkeys(constants, ()), **dims}
        )
        # A stage mapped per node computes on the slice of one cell, whose axes the mapping already pairs.
        axes = None if per_node else getattr(laid, "env", None)
        code = known.jaxcode(equation, constants, dims=dims, laid_axes=axes)
    except ValueError as error:
        raise ValueError(f"Observation {names.of!r}: {error}") from None
    return {
        "locals": [
            *((source, f"_obs_data(obs.{source})") for source in sources),
            *sorted(node_arrays.items()),
            *bound.items(),
        ],
        "code": code,
        "read": sorted({*sources, *bound}),
        "per_node": per_node,
        "skip_t": constants.get("skip_t", 0) if is_windowed_reducer(step_identity(stage)) else None,
    }
