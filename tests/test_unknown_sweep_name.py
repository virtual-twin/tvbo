"""An exploration axis over a name nothing declares is refused before the run, since every cell of its grid would return the same result."""

import pytest

from tvbo import SimulationExperiment

SPEC = """
label: decay
dynamics:
  name: Decay
  parameters: {{rate: {{value: 1.0}}, drive: {{value: 0.0}}}}
  coupling_inputs: {{c: {{}}}}
  state_variables: {{x: {{initial_value: 1.0, equation: {{rhs: "drive + c + pulse - rate*x"}}}}}}
network:
  number_of_nodes: 2
  coupling: {{Linear: {{name: Linear, parameters: {{a: {{value: 0.1}}, b: {{value: 0.0}}}}}}}}
events:
  pulse: {{name: pulse, event_type: stimulus, parameters: {{onset: {{value: 0.5}}}}, equation: {{rhs: "Piecewise((1.0, t > onset), (0.0, True))"}}}}
integration: {{method: euler, step_size: 0.1, duration: 1.0}}
explorations:
  sweep: {{space: [{{parameter: {axis}, explored_values: [0.5, 1.0]}}]}}
"""


def _render(axis):
    return SimulationExperiment.from_string(SPEC.format(axis=axis)).render_code("tvboptim")


@pytest.mark.parametrize("axis", ["rate", "Decay.rate", "Linear.a", "pulse.onset", "pulse.amplitude"])
def test_a_declared_name_is_swept(axis):
    assert _render(axis)


@pytest.mark.parametrize(
    ("axis", "owner", "suggestion"),
    [
        ("rat", "the dynamics 'Decay'", "did you mean 'rate'"),
        ("Decay.drvie", "the dynamics 'Decay'", "did you mean 'drive'"),
        ("onset", "the dynamics 'Decay'", "Declared: drive, rate"),
        ("Linear.gain", "coupling 'Linear'", "Declared: a, b"),
        ("pulse.onsett", "external input 'pulse'", "did you mean 'onset'"),
        ("execution.random_sed", "the execution", "did you mean 'random_seed'"),
    ],
)
def test_an_undeclared_name_is_refused_with_its_owner(axis, owner, suggestion):
    with pytest.raises(ValueError, match="declares no parameter") as refused:
        _render(axis)
    assert owner in str(refused.value) and suggestion in str(refused.value)
