"""Functional tests for Julia-based backends."""

from pathlib import Path

import pytest

from tests.functional.simulation_backends_shared import (
    _HAVE_JULIACALL,
    COUPLED_MODEL_FILES,
    COUPLED_MODEL_IDS,
    _assert_timeseries,
)
from tvbo.classes.dynamics import Dynamics
from tvbo.classes.experiment import SimulationExperiment

_JULIA_MODE_UNSUPPORTED = {
    "ReducedSetHindmarshRose": "mode-axis model: nd/mtk backends have no mode-axis state layout yet",
    "ReducedSetFitzHughNagumo": "mode-axis model: nd/mtk backends have no mode-axis state layout yet",
    "StefanescuJirsa2D": "mode-axis model: nd/mtk backends have no mode-axis state layout yet",
    "StefanescuJirsa3D": "mode-axis model: nd/mtk backends have no mode-axis state layout yet",
}
"""Multi-mode models (``number_of_modes > 1``) the NetworkDynamics.jl and ModelingToolkit.jl backends cannot run: their scalar-per-variable templates have no mode-axis state layout, so these stay xfailed. ``test_run_julia`` (DifferentialEquations.jl) does run them, contracting ``mode_dot``/``mode_sum`` over the mode axis to match jax/tvb at per-mode correlation 1.0. Mirrors ``_PYRATES_UNSUPPORTED``."""

# NetworkDynamics-specific: the stiff KIonEx ion-exchange model diverges under the nd solver, driving a concentration negative so a Nernst-potential log() hits a negative argument (Julia raises DomainError where numpy returns NaN). It runs correctly on the diffeq / jax / tvb backends.
_ND_UNSUPPORTED = {
    "KIonEx": "stiff ion-exchange model diverges under the nd solver (log of negative concentration)",
}


@pytest.mark.julia
@pytest.mark.backend_julia
@pytest.mark.xdist_group("julia")
@pytest.mark.skipif(not _HAVE_JULIACALL, reason="juliacall not installed")
class TestJuliaBackends:
    """Single-node tests for Julia-based simulation backends."""

    @pytest.mark.backend_julia_diffeq
    @pytest.mark.parametrize("model_file", COUPLED_MODEL_FILES, ids=COUPLED_MODEL_IDS)
    def test_run_julia(self, model_file):
        """Run single-node simulation via DifferentialEquations.jl.

        Multi-mode models run here too: the DifferentialEquations.jl template lays each state variable out as a length-n_modes block (see tvbo-julia-model.jl.mako) and the result carries a ``mode`` axis.
        """
        model = Dynamics.from_file(model_file)
        exp = SimulationExperiment(dynamics=model)

        result = exp.run("julia")
        _assert_timeseries(result, model)

    @pytest.mark.backend_networkdynamics
    @pytest.mark.parametrize("model_file", COUPLED_MODEL_FILES, ids=COUPLED_MODEL_IDS)
    def test_run_networkdynamics(self, model_file):
        """Run single-node simulation via NetworkDynamics.jl."""
        reason = _JULIA_MODE_UNSUPPORTED.get(model_file.stem) or _ND_UNSUPPORTED.get(model_file.stem)
        if reason:
            pytest.xfail(reason)
        model = Dynamics.from_file(model_file)
        exp = SimulationExperiment(dynamics=model)

        result = exp.run("networkdynamics")
        _assert_timeseries(result, model)

    @pytest.mark.backend_networkdynamics
    def test_an_edge_output_has_the_times_of_the_run(self):
        """The course of each line's flow is sampled where the states are, the state the run opens on left out of both."""
        docs = Path(__file__).parents[2] / "docs/Interoperability/NetworkDynamics.jl"
        result = SimulationExperiment.from_file(str(docs / "yaml/diffusion.yaml")).run("networkdynamics")
        flow = result.edge_data["coupling"]
        assert flow.dims == ("time", "edge")
        assert flow.time.values.tolist() == result.integration.data.time.values.tolist()

    @pytest.mark.backend_mtk
    @pytest.mark.parametrize("model_file", COUPLED_MODEL_FILES, ids=COUPLED_MODEL_IDS)
    def test_run_mtk(self, model_file):
        """Run single-node simulation via ModelingToolkit.jl."""
        reason = _JULIA_MODE_UNSUPPORTED.get(model_file.stem)
        if reason:
            pytest.xfail(reason)
        model = Dynamics.from_file(model_file)
        exp = SimulationExperiment(dynamics=model)

        result = exp.run("mtk")
        _assert_timeseries(result, model)
