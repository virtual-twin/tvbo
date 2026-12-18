"""The experiment `Hold` that observation tests build on: four uncoupled nodes held at 2, Euler at 1 ms for 4 ms in float64, so every sample of every node is 2 and what a step computes is known in closed form."""

import yaml

from tvbo import SimulationExperiment

HOLD = """
id: 1
dynamics:
  name: Hold
  parameters: {c: {value: 0.0}}
  state_variables: {x: {initial_value: 2.0, equation: {rhs: "-c * x"}}}
  output: [x]
network: {number_of_nodes: 4, nodes: [{id: 0}, {id: 1}, {id: 2}, {id: 3}], edges: []}
integration: {method: euler, step_size: 1.0, duration: 4.0, transient_time: 0.0, unit: ms}
execution: {random_seed: 0, precision: float64}
"""


def hold_experiment(functions=None, observations=None) -> SimulationExperiment:
    """`Hold` (:data:`HOLD`) declaring the experiment *functions* and *observations*, each a mapping or its YAML text."""
    spec = yaml.safe_load(HOLD)
    for key, value in {"functions": functions, "observations": observations}.items():
        if value is not None:
            spec[key] = yaml.safe_load(value) if isinstance(value, str) else value
    return SimulationExperiment.from_string(yaml.safe_dump(spec))
