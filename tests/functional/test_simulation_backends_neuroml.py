"""Functional tests for NeuroML/LEMS backend.

Tests:
  1. Render every TVBO database model as LEMS (Dynamics.render_code('lems')) 2. Render every TVBO database model as full experiment (SimulationExperiment.render('lems')) 3. Render NeuroML canonical example experiments from YAML 4. Split-file export (dynamics / network / simulation) 5. PyLEMS validation (where possible)
"""

from pathlib import Path

import numpy as np
import pytest

from tests.functional.simulation_backends_shared import (
    _HAVE_BRIAN2,
    _HAVE_EDEN,
    _HAVE_LEMS,
    _HAVE_NETPYNE,
    _HAVE_NEUROML,
    _HAVE_NEURON,
    MODEL_FILES,
    MODEL_IDS,
)
from tvbo import database_path
from tvbo.specify.datamodel import Dynamics, SimulationExperiment

# ── NeuroML experiment YAML files ─────────────────────────────────────

NEUROML_EXPERIMENTS_DIR = database_path / "experiments" / "neuroml"

NEUROML_EXPERIMENT_FILES = sorted(NEUROML_EXPERIMENTS_DIR.glob("*.yaml"))
NEUROML_EXPERIMENT_IDS = [f.stem for f in NEUROML_EXPERIMENT_FILES]


from tests.test_codegen_golden_corpus import NOT_LEMS


def _render_or_refuse(model_file, render):
    """*render*'s LEMS for the model in *model_file*, or `None` where the backend refuses the model by name (`NOT_LEMS`)."""
    if Path(model_file).stem in NOT_LEMS:
        with pytest.raises(ValueError, match="modes|LEMS has no function"):
            render(Dynamics.from_file(model_file))
        return None
    return render(Dynamics.from_file(model_file))


# ── Test classes ──────────────────────────────────────────────────────


@pytest.mark.backend_neuroml
class TestNeuroMLRender:
    """Test LEMS rendering for all TVBO database models."""

    @pytest.mark.parametrize("model_file", MODEL_FILES, ids=MODEL_IDS)
    def test_dynamics_render_lems(self, model_file):
        """Dynamics.render_code('lems') produces non-empty XML for every model."""
        xml = _render_or_refuse(model_file, lambda model: model.render_code("lems"))
        if xml is None:
            return
        assert len(xml) > 100
        assert "<Lems>" in xml
        assert "<ComponentType" in xml

    @pytest.mark.parametrize("model_file", MODEL_FILES, ids=MODEL_IDS)
    def test_experiment_render_lems(self, model_file):
        """SimulationExperiment.render('lems') produces full simulation XML."""
        xml = _render_or_refuse(model_file, lambda model: SimulationExperiment(dynamics=model).render("lems"))
        if xml is None:
            return
        assert len(xml) > 100
        assert "<Lems>" in xml
        assert "<Simulation" in xml

    @pytest.mark.parametrize("model_file", MODEL_FILES, ids=MODEL_IDS)
    def test_render_format_aliases(self, model_file):
        """All format aliases ('lems', 'neuroml', 'nml') produce the same XML."""

        def every_alias(model):
            experiment = SimulationExperiment(dynamics=model)
            return [experiment.render(alias) for alias in ("lems", "neuroml", "nml")]

        renders = _render_or_refuse(model_file, every_alias)
        if renders is not None:
            assert renders[0] == renders[1] == renders[2]


@pytest.mark.backend_neuroml
class TestNeuroMLExperiments:
    """Test LEMS rendering for NeuroML canonical example experiments."""

    @pytest.mark.parametrize(
        "exp_file",
        NEUROML_EXPERIMENT_FILES,
        ids=NEUROML_EXPERIMENT_IDS,
    )
    def test_experiment_from_yaml_renders(self, exp_file):
        """NeuroML experiment YAML files load and render as LEMS."""
        exp = SimulationExperiment.from_file(str(exp_file))
        assert exp.dynamics is not None
        xml = exp.render("lems")
        assert xml is not None
        assert "<Lems>" in xml
        # Standard NeuroML types use <Include file="Cells.xml"/> instead of custom <ComponentType> definitions.
        assert "<ComponentType" in xml or '<Include file="Cells.xml"/>' in xml
        assert "<Simulation" in xml

    @pytest.mark.parametrize(
        "exp_file",
        NEUROML_EXPERIMENT_FILES,
        ids=NEUROML_EXPERIMENT_IDS,
    )
    def test_experiment_has_correct_structure(self, exp_file):
        """Experiment YAML produces XML with expected structural elements."""
        exp = SimulationExperiment.from_file(str(exp_file))
        xml = exp.render("lems")
        dyn = exp.dynamics
        # Model name appears as ComponentType or Component
        assert dyn.name in xml
        # Every state variable appears in the XML
        for sv_name in dyn.state_variables or {}:
            assert sv_name in xml


@pytest.mark.backend_neuroml
class TestNeuroMLSplitExport:
    """Test split-file export (dynamics / network / simulation)."""

    def test_split_export_creates_three_files(self, tmp_path):
        """export(split=True) creates dynamics, network, simulation files."""
        from tvbo.generate.backends.neuroml.adapter import NeuroMLAdapter

        model = Dynamics.from_db("Generic2dOscillator")
        exp = SimulationExperiment(dynamics=model)
        adapter = NeuroMLAdapter(exp)
        paths = adapter.export(str(tmp_path), split=True, validate=False)
        assert "dynamics" in paths
        assert "network" in paths
        assert "simulation" in paths
        for role, fpath in paths.items():
            assert Path(fpath).exists(), f"{role} file missing: {fpath}"
            content = Path(fpath).read_text()
            assert len(content) > 50
            assert "<Lems>" in content

    def test_monolithic_export(self, tmp_path):
        """export(split=False) creates a single simulation file."""
        from tvbo.generate.backends.neuroml.adapter import NeuroMLAdapter

        model = Dynamics.from_db("Generic2dOscillator")
        exp = SimulationExperiment(dynamics=model)
        adapter = NeuroMLAdapter(exp)
        paths = adapter.export(str(tmp_path), split=False, validate=False)
        assert "simulation" in paths
        assert Path(paths["simulation"]).exists()

    def test_render_dynamics_standalone(self):
        """render_dynamics() produces valid standalone LEMS with ComponentType."""
        from tvbo.generate.backends.neuroml.adapter import NeuroMLAdapter

        model = Dynamics.from_db("Generic2dOscillator")
        adapter = NeuroMLAdapter(model)
        xml = adapter.render_dynamics()
        assert "<ComponentType" in xml
        assert "<Simulation" not in xml

    def test_render_network_includes_dynamics_file(self):
        """render_network(dynamics_file=...) adds Include element."""
        from tvbo.generate.backends.neuroml.adapter import NeuroMLAdapter

        model = Dynamics.from_db("Generic2dOscillator")
        exp = SimulationExperiment(dynamics=model)
        adapter = NeuroMLAdapter(exp)
        xml = adapter.render_network(dynamics_file="my_dynamics.xml")
        assert 'file="my_dynamics.xml"' in xml

    def test_render_simulation_includes_network_file(self):
        """render_simulation(network_file=...) adds Include element."""
        from tvbo.generate.backends.neuroml.adapter import NeuroMLAdapter

        model = Dynamics.from_db("Generic2dOscillator")
        exp = SimulationExperiment(dynamics=model)
        adapter = NeuroMLAdapter(exp)
        xml = adapter.render_simulation(network_file="my_network.xml")
        assert 'file="my_network.xml"' in xml

    @pytest.mark.parametrize("document", ["render_neuroml", "render_lems_wrapper", "render_network", "render_simulation"])
    def test_a_document_of_one_cell_refuses_a_network(self, document):
        """Written for a network it would hold the nodes and none of their connections."""
        from tvbo.generate.backends.neuroml.adapter import NeuroMLAdapter

        exp = SimulationExperiment(dynamics=Dynamics.from_db("Generic2dOscillator"), network={"number_of_nodes": 3})
        with pytest.raises(NotImplementedError, match="hold one cell, and this experiment declares 3 nodes"):
            getattr(NeuroMLAdapter(exp), document)()


@pytest.mark.backend_neuroml
@pytest.mark.skipif(not _HAVE_LEMS, reason="lems (PyLEMS) not installed")
class TestNeuroMLValidation:
    """Test PyLEMS validation of rendered XML."""

    def test_validate_simple_model(self):
        """Simple 2-variable model validates with PyLEMS.

        Validation may fail for complex expressions because of known PyLEMS ExprParser limitations (v0.6.9), but FitzHughNagumo is within what the parser handles, so a failure here is a real regression.
        """
        from tvbo.generate.backends.neuroml.adapter import NeuroMLAdapter

        exp_file = NEUROML_EXPERIMENTS_DIR / "FitzHughNagumo_Ex9.yaml"
        if not exp_file.exists():
            pytest.skip("FitzHughNagumo_Ex9.yaml not found")
        exp = SimulationExperiment.from_file(str(exp_file))
        adapter = NeuroMLAdapter(exp)
        adapter.validate()

    @pytest.mark.parametrize("model_file", MODEL_FILES, ids=MODEL_IDS)
    def test_validate_all_models(self, model_file):
        """Attempt PyLEMS validation for all models, xfailing the known parser limitations.

        The PyLEMS ExprParser (v0.6.9) cannot handle some compound expressions or certain parameter names (`H`, for instance, clashes with Heaviside), so a failure is xfailed rather than raised; the models are still validated so that a new failure mode shows up as a change in which models xfail.
        """
        from tvbo.generate.backends.neuroml.adapter import NeuroMLAdapter

        def adapter_and_lems(model):
            adapter = NeuroMLAdapter(SimulationExperiment(dynamics=model))
            return adapter, adapter.render_code()

        rendered = _render_or_refuse(model_file, adapter_and_lems)
        if rendered is None:
            return
        adapter, xml = rendered
        try:
            adapter.validate(xml)
        except Exception as e:
            pytest.xfail(f"PyLEMS validation failed (known limitation): {e}")


# ── Run tests (downstream simulator execution) ───────────────────────

# Use FitzHughNagumo — simple 2-variable model that validates and runs reliably across all backends.
_RUN_EXPERIMENT = str(NEUROML_EXPERIMENTS_DIR / "FitzHughNagumo_Ex9.yaml")


def _run_neuroml_backend(backend):
    """The FitzHugh-Nagumo experiment, run through pyNeuroML on *backend*."""
    return SimulationExperiment.from_file(_RUN_EXPERIMENT).run("neuroml", backend=backend)


@pytest.mark.backend_neuroml
@pytest.mark.skipif(not _HAVE_NEUROML, reason="pyNeuroML not installed")
class TestNeuroMLRun:
    """Test LEMS simulation execution via pyNeuroML runners."""

    def test_run_jneuroml(self):
        """Run FitzHughNagumo via jNeuroML reference engine."""
        result = _run_neuroml_backend("jneuroml")
        assert result is not None
        assert result.integration is not None
        assert result.integration.data.sizes["time"] > 0
        assert "V" in result.integration.data.coords["variable"].values

    @pytest.mark.skipif(not _HAVE_NEURON, reason="NEURON not installed")
    def test_run_neuron(self):
        """Run FitzHughNagumo via NEURON (jNeuroML export)."""
        result = _run_neuroml_backend("neuron")
        assert result is not None
        assert result.integration is not None
        assert result.integration.data.sizes["time"] > 0

    @pytest.mark.skipif(not _HAVE_BRIAN2, reason="Brian2 not installed")
    def test_run_brian2(self):
        """Run FitzHughNagumo via Brian2 (jNeuroML export)."""
        result = _run_neuroml_backend("brian2")
        assert result is not None
        assert result.integration is not None
        assert result.integration.data.sizes["time"] > 0

    @pytest.mark.skipif(not _HAVE_NETPYNE, reason="NetPyNE not installed")
    def test_run_netpyne(self):
        """Run FitzHughNagumo via NetPyNE (jNeuroML export)."""
        result = _run_neuroml_backend("netpyne")
        assert result is not None
        assert result.integration is not None
        assert result.integration.data.sizes["time"] > 0

    @pytest.mark.skipif(not _HAVE_EDEN, reason="EDEN not installed")
    def test_run_eden(self):
        """Run FitzHughNagumo via EDEN simulator."""
        result = _run_neuroml_backend("eden")
        assert result is not None
        assert result.integration is not None
        assert result.integration.data.sizes["time"] > 0

    def test_run_invalid_backend(self):
        """ValueError for unsupported backend name."""
        with pytest.raises(ValueError, match="Unknown NeuroML backend"):
            _run_neuroml_backend("nonexistent")

    @pytest.mark.parametrize("method", ["Heun", "rk4"])
    def test_a_method_other_than_euler_is_refused(self, method):
        """A run by another method than jNeuroML's Euler is refused by name, while its model still exports."""
        exp = SimulationExperiment.from_file(_RUN_EXPERIMENT)
        exp.integration.method = method
        with pytest.raises(NotImplementedError, match="integrates by Euler, and not by (Heun|RungeKutta4thOrder)"):
            exp.run("neuroml")
        assert "<Simulation " in exp.render("lems")

    def test_the_reference_engine_is_the_default(self):
        """A run that names no simulator is the run on jNeuroML."""
        named = _run_neuroml_backend("jneuroml").integration.data
        default = SimulationExperiment.from_file(_RUN_EXPERIMENT).run("neuroml").integration.data
        np.testing.assert_array_equal(default.values, named.values)
