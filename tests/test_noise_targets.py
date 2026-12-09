"""An integration-level noise drives the state variables its ``targets`` names, and those alone, on every backend that takes noise.

No backend read ``Noise.targets``: a Jansen-Rit column declaring ``targets: [y4]`` was driven on all six state variables, which put noise straight into ``y0`` and changed the rhythm the column settles into. `tvbo.utils.noise_targets` is now the one reader of the slot, `SimulationExperiment.noise_sigma_array` gives the integration's amplitude to the targeted state variables only, and every backend takes its per-state amplitudes from that array.
"""

from __future__ import annotations

import ast
import math
import re

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.classes.noise import Noise

SIGMA = 0.002
DT = 0.1
STATES = ["y0", "y1", "y2", "y3", "y4", "y5"]
COLUMN = f"""
label: column
dynamics: {{iri: tvbo:models/JansenRit}}
network: {{number_of_nodes: 1}}
integration:
  method: Euler
  step_size: {DT}
  duration: 50.0
  noise:
    parameters: {{sigma: {{value: {SIGMA}}}}}
"""


def _column(targets=None) -> SimulationExperiment:
    """The one-node Jansen-Rit column, its integration noise targeting *targets*, or naming no target when ``None``."""
    return SimulationExperiment.from_string(COLUMN + ("" if targets is None else f"    targets: {targets}\n"))


def _profile(targets) -> list[float]:
    """The amplitude each state variable should get: ``SIGMA`` on the targets, every state variable when ``None``."""
    return [SIGMA if targets is None or name in targets else 0.0 for name in STATES]


def _literal(pattern: str, code: str):
    """The Python literal *pattern*'s one group captures in *code*."""
    match = re.search(pattern, code, re.DOTALL)
    assert match, f"no match for {pattern!r}"
    return ast.literal_eval(match[1])


def _tvboptim(code):
    """The states tvboptim's `AdditiveNoise` applies to, each at the one sigma `create_network` defaults to."""
    driven = _literal(r"apply_to=(\[[^\]]*\])", code)
    return [_literal(r"noise_sigma: float = ([\d.e-]+)", code) if name in driven else 0.0 for name in STATES]


def _tvb(code):
    """TVB takes the dispersion ``nsig = sigma**2 / 2`` per state variable."""
    return [math.sqrt(2.0 * nsig) for nsig in _literal(r"Additive\(nsig=np\.array\((\[[^\]]*\])\)\)", code)]


def _jax(code):
    """JAX falls back to the experiment's per-state vector when the run supplies none."""
    return _literal(r"else jnp\.array\((\[[^\]]*\])\)", code)


def _cuda(code):
    """The CUDA kernel adds ``sigma * sqrt_dt * N(0, 1)`` to the update of each driven state variable."""
    drawn = {name: float(sigma) for name, sigma in re.findall(r"(\w+) \+= ([\d.e-]+)f \* sqrt_dt \* curand_normal", code)}
    return [drawn.get(name, 0.0) for name in STATES]


def _julia(code):
    """DifferentialEquations.jl integrates an `SDEProblem` whose diagonal diffusion lists each state variable's sigma."""
    assert "SDEProblem" in code
    listed = {name: float(sigma) for sigma, name in re.findall(r"^\s*([\d.e-]+), # (\w+)$", code, re.MULTILINE)}
    return [listed[name] for name in STATES]


def _networkdynamics(code):
    """NetworkDynamics.jl's noise function sets each node's diffusion from one per-state sigma vector."""
    assert "SDEProblem" in code
    return _literal(r"sigma = (\[[^\]]*\])", code)


AMPLITUDES = {
    "tvboptim": _tvboptim,
    "tvb": _tvb,
    "jax": _jax,
    "cuda": _cuda,
    "julia": _julia,
    "networkdynamics": _networkdynamics,
}


@pytest.mark.parametrize("targets", [["y4"], None], ids=["targets-y4", "no-targets"])
def test_the_amplitude_reaches_the_targeted_state_variables_alone(targets):
    """The shared array gives the integration's sigma to the targets; a noise naming none drives every state variable."""
    assert list(_column(targets).noise_sigma_array) == pytest.approx(_profile(targets))


@pytest.mark.parametrize("backend", list(AMPLITUDES))
@pytest.mark.parametrize("targets", [["y4"], None], ids=["targets-y4", "no-targets"])
def test_every_backend_emits_the_targeted_amplitudes(backend, targets):
    """The code each noise-taking backend emits drives the targets at the declared sigma and nothing else."""
    code = _column(targets).render_code(backend)
    assert AMPLITUDES[backend](code) == pytest.approx(_profile(targets), rel=1e-12)


def test_an_unknown_target_is_refused_by_name():
    """A target that is no state variable of the model is refused, naming it and the state variables there are."""
    experiment = _column(["y9"])
    with pytest.raises(ValueError, match=r"\['y9'\].*'y0', 'y1'"):
        _ = experiment.noise_sigma_array
    with pytest.raises(ValueError, match=r"\['y9'\]"):
        experiment.render_code("tvboptim")


def test_a_state_variable_s_own_amplitude_wins_and_tvboptim_refuses_two():
    """A state variable's own noise keeps its amplitude beside the targets, and tvboptim, whose `AdditiveNoise` takes one sigma, refuses the two amplitudes rather than drive both at the first."""
    experiment = _column(["y4"])
    experiment.dynamics.state_variables["y0"].noise = Noise(parameters={"sigma": {"value": 0.01}})
    assert list(experiment.noise_sigma_array) == pytest.approx([0.01, 0.0, 0.0, 0.0, SIGMA, 0.0])
    with pytest.raises(ValueError, match="different amplitudes"):
        experiment.render_code("tvboptim")


def test_a_noise_rendered_without_its_model_refuses_a_target():
    """A noise rendered on its own has no state variables to resolve a target against, so it refuses rather than drive them all."""
    with pytest.raises(ValueError, match=r"\['y4'\].*render its experiment"):
        Noise(parameters={"sigma": {"value": SIGMA}}, targets=["y4"]).render_code("tvb")


def test_the_report_states_the_targets():
    """The experiment's report names the state variables the noise drives."""
    assert "targets=y4" in _column(["y4"]).report()


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("tvboptim", marks=pytest.mark.backend_tvboptim),
        pytest.param("tvb", marks=pytest.mark.backend_tvb),
        pytest.param("jax", marks=pytest.mark.backend_jax),
    ],
)
def test_a_run_targeting_y4_leaves_y0_undriven(backend):
    """With the noise on ``y4``, each Euler step of ``y0`` is its drift ``y3 * dt`` alone; noise naming no target puts its draw into ``y0`` as well.

    ``y0' = y3`` in Jansen-Rit, so the residual ``y0[k+1] - y0[k] - dt * y3[k]`` of a recorded Euler step is rounding error where ``y0`` is undriven and of the order of ``sigma * sqrt(dt)`` where it is driven.
    """

    def residual(targets):
        data = _column(targets).run(backend).integration.data
        y0, y3 = (np.asarray(data.sel(variable=name)).ravel() for name in ("y0", "y3"))
        return np.abs(y0[1:] - y0[:-1] - DT * y3[:-1]).max()

    assert residual(["y4"]) < 1e-12
    assert residual(None) > 0.1 * SIGMA * math.sqrt(DT)
