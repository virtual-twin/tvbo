"""An integration-level noise drives the state variables its ``targets`` names, and those alone, on every backend that takes noise.

A Jansen-Rit column declaring ``targets: [y4]`` is driven on ``y4`` alone, so no noise enters ``y0``. `tvbo.utils.noise_targets` is the one reader of the slot, `SimulationExperiment.noise_sigma_array` gives the integration's amplitude to the targeted state variables only, and every backend takes its per-state amplitudes from that array.
"""

from __future__ import annotations

import ast
import math
import re

import numpy as np
import pytest

from tvbo import SimulationExperiment
from tvbo.classes.noise import Noise
from tvbo.export.registry import refuse_undrawn_noise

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


TARGETS = pytest.mark.parametrize("targets", [["y4"], None], ids=["targets-y4", "no-targets"])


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


@TARGETS
def test_the_amplitude_reaches_the_targeted_state_variables_alone(targets):
    """The shared array gives the integration's sigma to the targets; a noise naming none drives every state variable."""
    assert list(_column(targets).noise_sigma_array) == pytest.approx(_profile(targets))


@pytest.mark.parametrize("backend", list(AMPLITUDES))
@TARGETS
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
    with pytest.raises(
        ValueError, match=r"different amplitudes.*per-state amplitude \(jax, julia, networkdynamics, rateml-cuda, tvb\)"
    ):
        experiment.render_code("tvboptim")


def test_a_noise_rendered_without_its_model_refuses_a_target():
    """A noise rendered on its own has no state variables to resolve a target against, so it refuses rather than drive them all."""
    with pytest.raises(ValueError, match=r"\['y4'\].*render its experiment"):
        Noise(parameters={"sigma": {"value": SIGMA}}, targets=["y4"]).render_code("tvb")


@pytest.mark.parametrize("backend", ["modelingtoolkit", "neuroml", "lems", "pyrates", "python"])
@TARGETS
def test_a_backend_that_draws_no_noise_refuses_it_by_name(backend, targets):
    """ModelingToolkit.jl, NeuroML, PyRates and the plain Python runner draw no noise, so each refuses one, naming the state variables it drives and the backends that draw it (`ExportFormat.noise`), rather than integrate the model without it; a run-only backend refuses on the run path."""
    driven = ", ".join(name for name in STATES if targets is None or name in targets)
    message = rf"the {backend} backend draws no noise, so the noise this experiment declares on {driven} would be dropped\. Run it on a backend that draws noise \(jax, julia, networkdynamics, rateml-cuda, tvb, tvboptim\)"
    experiment = _column(targets)
    with pytest.raises(NotImplementedError, match=message):
        experiment.run(backend) if backend in ("pyrates", "python") else experiment.render_code(backend)


def test_brian2_refuses_the_noise_of_the_whole_run():
    """Brian2 draws the noise a state variable declares itself and never reads ``integration.noise``, so it refuses one, by `render` and by `run` alike."""
    experiment = _column(["y4"])
    for start in (experiment.render_code, experiment.run):
        with pytest.raises(
            NotImplementedError, match=r"brian2 backend draws only the noise a state variable declares itself.*Declare `noise`"
        ):
            start("brian2")


def test_brian2_passes_over_a_noise_no_state_variable_takes():
    """Where each targeted state variable declares its own amplitude, ``integration.noise`` drives nothing on any backend, so Brian2 has nothing to drop."""
    experiment = _column(["y4"])
    experiment.dynamics.state_variables["y4"].noise = Noise(parameters={"sigma": {"value": 0.01}})
    refuse_undrawn_noise(experiment, "brian2")


def test_the_report_states_the_targets():
    """The experiment's report names the state variables the noise drives."""
    assert "targets=y4" in _column(["y4"]).report()


def _driven(backend, targets) -> set[str]:
    """The state variables a run of the column on *backend* drives: those whose recorded Euler steps depart from the deterministic drift.

    The residual ``x[k+1] - x[k] - dt * f(x[k])`` of a recorded step, with the drift ``f`` evaluated by the column's TVB model, is rounding error where a state variable is undriven and of the order of ``sigma * sqrt(dt)`` where it is driven.
    """
    experiment = _column(targets)
    data = experiment.run(backend).integration.data
    x = np.stack([np.asarray(data.sel(variable=name)).ravel() for name in STATES])
    model = experiment.dynamics.execute("tvb")
    drift = model.dfun(x[:, :-1, None], np.zeros((len(model.cvar), x.shape[1] - 1, 1)))[..., 0]
    residual = dict(zip(STATES, np.abs(x[:, 1:] - x[:, :-1] - DT * drift).max(axis=1), strict=True))
    assert all(r < 1e-9 or r > 0.1 * SIGMA * math.sqrt(DT) for r in residual.values()), residual
    return {name for name, r in residual.items() if r > 1e-9}


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("tvboptim", marks=pytest.mark.backend_tvboptim),
        pytest.param("tvb", marks=pytest.mark.backend_tvb),
        pytest.param("jax", marks=pytest.mark.backend_jax),
    ],
)
def test_a_run_drives_the_targeted_state_variables_alone(backend):
    """With the noise on ``y4``, ``y4`` alone departs from its drift and ``y0`` follows ``y3`` exactly; noise naming no target drives every state variable."""
    assert _driven(backend, ["y4"]) == {"y4"}
    assert _driven(backend, None) == set(STATES)
