"""An optimization loss argument may source its array with ``used:``: the reference is one the experiment declares, so a kit stages what it reads, and a run that fits resolves it into the input the loss is called with."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest
import xarray as xr

from tvbo import SimulationExperiment
from tvbo.specify.sources.containers import analysis_container_path

MODULE = "loss_used_reference_losses"
"""The study-local module the loss is imported from, written per test beside the spec."""

TARGET = "        - {name: target, used: {analysis: target_level, output: target_level}}\n"
"""The loss argument under test, which reads the ``target_level`` analysis."""

SPEC = f"""
id: 1
dynamics:
  name: Leak
  parameters:
    k: {{value: 1.0}}
    tau: {{value: 5.0}}
  state_variables:
    x: {{initial_value: 0.0, equation: {{rhs: "(k - x) / tau"}}}}
  output: [x]
network:
  number_of_nodes: 1
  nodes: [{{id: 0, label: r0}}]
  edges: []
integration: {{method: euler, step_size: 0.1, duration: 4.0, unit: ms}}
observations:
  mean_x: {{source: [x], aggregation: mean}}
optimizations:
  fit:
    loss:
      callable: {{module: {MODULE}, name: squared_error}}
      arguments:
        - {{name: x, value: observations.mean_x.data}}
{TARGET}    free_parameters: [{{parameter: Leak.k}}]
    algorithm: adam
    learning_rate: 0.01
    max_iterations: 2
"""

runs_tvboptim = pytest.mark.skipif(not importlib.util.find_spec("tvboptim"), reason="needs tvboptim")
"""Skips the tests that run the fit where tvboptim is missing; the declaration test needs no backend."""


@pytest.fixture
def study_module(tmp_path, monkeypatch):
    """A study-local loss module on ``sys.path``, as a recipe's ``code/`` puts one; its loss takes a ``weights`` it ignores, so a loss argument of that name is a parameter of the function and reaches the run's refusal of a name the run passes itself."""
    (tmp_path / f"{MODULE}.py").write_text(
        "import jax.numpy as jnp\n\n\ndef squared_error(x, target, weights=None):\n    return jnp.mean((x - target) ** 2)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, MODULE, raising=False)


def _store_target(root, value: float) -> None:
    """Write the ``target_level`` analysis container the loss argument reads."""
    path = analysis_container_path(root, "target_level")
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"target_level": xr.DataArray(value)}).to_netcdf(path, engine="h5netcdf")


def _fit(root, spec: str = SPEC):
    """Run only the fit, reading its loss targets from *root*."""
    return SimulationExperiment.from_string(spec).run("tvboptim", mode="optimization", results_root=root, quiet=True)


def _first_loss(root) -> float:
    """The fit's recorded loss at its first step, with the loss target read from *root*."""
    ((_, fit),) = _fit(root).optimizations.items()
    history = np.asarray(fit.loss_trajectory, dtype=float)
    assert history.size and np.all(np.isfinite(history)), history
    return float(history[0])


def test_a_loss_argument_reference_is_declared_so_a_kit_stages_it():
    assert SimulationExperiment.from_string(SPEC).referenced_analyses() == ["target_level"]


@runs_tvboptim
@pytest.mark.backend_tvboptim
@pytest.mark.usefixtures("study_module")
def test_the_loss_reads_the_referenced_array(tmp_path):
    """Against a stored target of 0 the first loss is the squared mean of x, which is positive; against 3 it is that mean's squared distance from 3."""
    _store_target(tmp_path / "zero", 0.0)
    _store_target(tmp_path / "three", 3.0)
    mean_x = np.sqrt(_first_loss(tmp_path / "zero"))
    np.testing.assert_allclose(_first_loss(tmp_path / "three"), (mean_x - 3.0) ** 2, rtol=1e-6)


@runs_tvboptim
@pytest.mark.backend_tvboptim
@pytest.mark.usefixtures("study_module")
def test_a_missing_reference_fails_instead_of_skipping_the_fit(tmp_path):
    with pytest.raises(FileNotFoundError):
        SimulationExperiment.from_string(SPEC).run("tvboptim", results_root=tmp_path, quiet=True)


@runs_tvboptim
@pytest.mark.backend_tvboptim
@pytest.mark.usefixtures("study_module")
def test_a_run_that_does_not_fit_does_not_read_the_reference(tmp_path):
    result = SimulationExperiment.from_string(SPEC).run("tvboptim", mode="simulation", results_root=tmp_path, quiet=True)
    assert result.integration.data is not None


@runs_tvboptim
@pytest.mark.backend_tvboptim
@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (SPEC.replace(TARGET, TARGET + TARGET.replace("name: target", "name: weights")), "input the run passes itself"),
        (
            SPEC + SPEC[SPEC.index("  fit:") :].replace("  fit:", "  fit_other:").replace("target_level", "other_level"),
            "reads two different references",
        ),
    ],
    ids=["run-input-name", "two-fits-one-name"],
)
@pytest.mark.usefixtures("study_module")
def test_a_loss_argument_that_would_read_the_wrong_array_is_refused(tmp_path, spec, match):
    with pytest.raises(ValueError, match=match):
        _fit(tmp_path, spec)
