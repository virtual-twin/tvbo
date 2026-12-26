"""Writes an experiment as a JAX program."""

from __future__ import annotations

from tvbo.generate.backends.base import StepAdapter
from tvbo.specify.elaboration.observations import resolve_observation_sampling
from tvbo.specify.records import keyed_items


class JaxAdapter(StepAdapter):
    """Writes a `SimulationExperiment` as a JAX program."""

    TEMPLATE = "tvbo-jax-sim.py.mako"

    DELAY_CARRIERS = ("length", "delay")

    def prepare_context(self) -> dict:
        """The context of a stepping backend, the sampling of every observation, the labels of the nodes, and whether each stage reads the coupling at its own state, as ``coupling_evaluation: per_stage`` declares, or at the step's.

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
            "obs_sampling": {name: resolve_observation_sampling(obs, step_size) for name, obs in observations},
            "per_stage_coupling": per_stage,
            "node_labels": [str(label) for label in experiment.network.node_labels] if experiment.network is not None else [],
        }
