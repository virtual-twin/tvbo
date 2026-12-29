"""Writes an experiment as a JAX program."""

from __future__ import annotations

import networkx as nx
from sympy import Symbol

from tvbo.generate.backends.base import StepAdapter
from tvbo.specify.elaboration.observations import resolve_observation_sampling
from tvbo.specify.records import keyed_items

STEP_ARGUMENTS = frozenset({"t", "noise", "stimulus"})
"""What only the integration step knows, beside the coupling inputs."""


def derived_outputs(model) -> dict[str, list[str]]:
    """The derived variables *model* outputs, split by where they can be computed, each part with every derived variable it needs, in the order to compute them.

    One that reads a coupling input or a step argument, itself or through another, is computed inside the step (``step_outputs``, needing ``step_derived``); any other is computed from the recorded states after the run (``trace_outputs``, needing ``trace_derived``).
    """
    derived = list(model.in_dependency_order("derived_variables"))
    graph = model.get_dependency_tree()
    reads = {
        name: {str(symbol) for symbol in nx.ancestors(graph, Symbol(name))} if Symbol(name) in graph else set()
        for name in derived
    }
    known_in_the_step = STEP_ARGUMENTS | set(model.coupling_inputs)
    outputs = [name for name in model.output or () if name in reads]
    step = [name for name in outputs if reads[name] & known_in_the_step]
    trace = [name for name in outputs if name not in step]

    def needed(names: list[str]) -> list[str]:
        wanted = set(names).union(*(reads[name] for name in names))
        return [name for name in derived if name in wanted]

    return {"step_outputs": step, "step_derived": needed(step), "trace_outputs": trace, "trace_derived": needed(trace)}


class JaxAdapter(StepAdapter):
    """Writes a `SimulationExperiment` as a JAX program."""

    TEMPLATE = "tvbo-jax-sim.py.mako"

    DELAY_CARRIERS = ("length", "delay")

    def prepare_context(self) -> dict:
        """The context of a stepping backend, the sampling of every observation, the labels of the nodes, the derived variables the program outputs (`derived_outputs`), and whether each stage reads the coupling at its own state, as ``coupling_evaluation: per_stage`` declares, or at the step's.

        Raises:
            NotImplementedError: ``per_stage`` over a delayed coupling, which the program reads off its history buffer at the step's delay.
        """
        experiment = self.experiment
        context = super().prepare_context()
        per_stage, coupling = self.coupling_evaluation() == "per_stage", context["coupling"]
        if per_stage and coupling is not None and coupling.delayed and experiment.horizon > 1:
            raise NotImplementedError(
                f"integration.coupling_evaluation: per_stage re-evaluates the coupling at every stage of {experiment.integration.method}, and the jax "
                f"backend reads the delayed coupling {coupling.name} off its history buffer at the step's delays, which it cannot shift to a stage's time. "
                "Run the network on tvboptim, which honours per_stage over a delayed coupling, or declare per_step."
            )
        observations = keyed_items(experiment.observations, "observations")
        step_size = experiment.integration.step_size
        return {
            **context,
            **derived_outputs(experiment.dynamics),
            "fmt": "jax",
            "obs_sampling": {name: resolve_observation_sampling(obs, step_size) for name, obs in observations},
            "per_stage_coupling": per_stage,
            "node_labels": [str(label) for label in experiment.network.node_labels] if experiment.network is not None else [],
        }
