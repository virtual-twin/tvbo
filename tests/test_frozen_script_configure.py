"""A kit freezes the script a run renders, so the frozen script integrates what ``run()`` integrates when every delay of the network vanishes.

A kit freezes its backend script with `freeze_backend_script`, and ``tvbo run --rendered`` runs that script through `SimulationExperiment.run`. When every delay vanishes, at an infinite conduction speed or on tract lengths of zero, `elaborate()` turns the couplings' declared `delayed` off, and the render, the frozen script and the run all read the elaborated experiment, so each integrates an instantaneous coupling. A delayed coupling at zero delay would read the incoming states from a history buffer that opens on the dynamics' default state, not on the drawn phases, so its first step would couple different phases and the trajectories would part from there.

A script the freeze cannot render leaves the kit to run that experiment in spec mode, which the freeze says in a warning rather than an info line.

The script is rendered from the kit's frozen spec, as spec mode renders it on the node, so it reads only what the kit carries: a network read from a BIDS folder as the `network.h5` frozen beside the spec, and a parameter's `source` file as the copy staged in the kit's `constants/`, where the frozen spec, which keeps the declared `source`, finds it from the kit root.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from tvbo import SimulationExperiment
from tvbo.cli import app
from tvbo.run.study.errors import StudyRunError
from tvbo.run.workflow.kit.frozen import freeze_backend_script, freeze_experiment_spec

pytest.importorskip("tvboptim")
pytestmark = pytest.mark.backend_tvboptim

N = 3
WEIGHTS = 0.5 * np.roll(np.eye(N), 1, axis=1) + 0.3 * np.roll(np.eye(N), -1, axis=1)
"""A ring with unequal weights each way, stored dense, so either script reads the weights the run hands it."""

VANISHING = {
    "infinite-speed": (float("inf"), 40.0 * (WEIGHTS > 0)),
    "zero-lengths": (3.0, np.zeros((N, N))),
}
"""The two ways every delay vanishes, as (conduction speed in mm/ms, tract lengths in mm)."""

SPEC = {
    "id": 1,
    "label": "three phase oscillators whose delays all vanish",
    "dynamics": {
        "name": "Kuramoto",
        "parameters": {"omega": {"value": 0.0628}},
        "coupling_inputs": {"c": {"name": "c"}},
        "state_variables": {
            "theta": {
                "equation": {"lhs": "Derivative(theta, t)", "rhs": "omega + c"},
                "variable_of_interest": True,
                "coupling_variable": True,
                "distribution": {"name": "Uniform", "domain": {"lo": 0.0, "hi": 6.283185307179586}},
            }
        },
        "output": ["theta"],
    },
    "network": {
        "number_of_nodes": N,
        "parameters": {"conduction_speed": {"name": "conduction_speed", "value": 3.0}},
        "coupling": {
            "KuramotoCoupling": {
                "delayed": True,
                "parameters": {"a": {"value": 0.2}, "N": {"value": 1.0}},
                "pre_expression": {"rhs": "sin(theta_j - theta_i)"},
                "post_expression": {"rhs": "a * gx / N"},
                "incoming_states": ["theta"],
                "local_states": ["theta"],
            }
        },
    },
    "integration": {"method": "RungeKutta4thOrder", "step_size": 0.5, "duration": 20.0, "transient_time": 0.0},
    "execution": {"random_seed": 0, "precision": "float64"},
}
"""Koller2024's zero-delay control in miniature: a Kuramoto coupling declared delayed, drawn phases and RK4, 40 steps."""


def _experiment(case):
    speed, lengths = VANISHING[case]
    spec = copy.deepcopy(SPEC)
    spec["network"]["parameters"]["conduction_speed"]["value"] = speed
    exp = SimulationExperiment(**spec)
    exp.network.set_matrix("weight", WEIGHTS)
    exp.network.set_matrix("length", lengths)
    return exp


def _freeze(exp, spec, kit):
    """The tvboptim script a kit under *kit* freezes for *exp* from the spec it freezes at *spec*, read back from the kit."""
    spec.parent.mkdir(parents=True, exist_ok=True)
    freeze_experiment_spec(exp, spec, kit, workflow_spec={}, bundle_root=None, written=set())
    assert freeze_backend_script(spec, None, kit, "tvboptim", "1") == "scripts/1.py"
    return (kit / "scripts" / "1.py").read_text(encoding="utf-8")


def _emit(spec, kit, engine="snakemake"):
    """The emission of the *engine* kit of the experiment file *spec* into *kit*, which succeeds."""
    made = CliRunner().invoke(app, ["workflow", engine, str(spec), "--backend", "tvboptim", "-o", str(kit)])
    assert made.exit_code == 0, made.output
    return made


@pytest.mark.parametrize("case", list(VANISHING))
def test_a_kit_freezes_the_script_a_run_renders_when_every_delay_vanishes(case, tmp_path):
    """The frozen script is the render, which builds no delayed graph, though the couplings declare themselves delayed."""
    assert _experiment(case).network.coupling["KuramotoCoupling"].delayed, "the coupling must declare itself delayed"
    frozen = _freeze(_experiment(case), tmp_path / "spec" / "1.yaml", tmp_path)
    assert "DenseLengthGraph(" not in frozen
    assert frozen == _experiment(case).render("tvboptim")


@pytest.mark.parametrize("case", list(VANISHING))
def test_a_frozen_script_integrates_what_run_integrates_when_every_delay_vanishes(case, tmp_path):
    """Running the frozen script gives the trajectory ``run()`` gives, element for element."""
    frozen = _experiment(case).run(
        "tvboptim", rendered_code=_freeze(_experiment(case), tmp_path / "spec" / "1.yaml", tmp_path)
    )
    reference = _experiment(case).run("tvboptim")
    data, expected = np.asarray(frozen.integration.data), np.asarray(reference.integration.data)
    assert np.ptp(expected[-1]) > 1e-3, "the phases must differ for the comparison to mean anything"
    np.testing.assert_array_equal(data, expected)


LAYERED = """
id: 1
label: Layered
dynamics:
  name: Leak
  parameters: {tau: {value: 5.0}}
  state_variables:
    x: {initial_value: 0.0, equation: {rhs: "-x / tau + c"}, coupling_variable: true}
  coupling_inputs: {c: {}}
  output: [x]
network:
  label: Regions
  number_of_nodes: 2
  node_template: {subnetwork: {label: Units, number_of_nodes: 3, node_template: {dynamics: Leak}}}
  edges:
    - {source: 0, target: 1, parameters: {weight: {value: 0.3}}, source_var: x, target_var: c, directed: true}
integration: {method: euler, step_size: 0.1, duration: 1.0, unit: ms}
"""
"""An experiment no backend renders: its network places a subnetwork on every node, and tvbo builds no strategy that lowers it."""


def test_a_script_the_kit_cannot_freeze_is_reported_as_a_warning(tmp_path, monkeypatch):
    """A render that fails at freeze is a warning naming the experiment and the error, and saying the kit runs it in spec mode."""
    warned = []
    monkeypatch.setattr("tvbo.run.workflow.kit.frozen.logger.warning", warned.append)
    spec = tmp_path / "layered.yaml"
    spec.write_text(LAYERED, encoding="utf-8")
    assert freeze_backend_script(spec, None, tmp_path, "tvboptim", "layered") is None
    (message,) = warned
    assert "experiment layered" in message
    assert "subnetworks" in message
    assert "its kit runs it in spec mode" in message


ROTOR = {
    "id": 1,
    "dynamics": {
        "name": "Rotor",
        "parameters": {"w": {"value": 0.0628}},
        "state_variables": {
            "x": {"initial_value": 1.0, "equation": {"rhs": "w * y"}},
            "y": {"initial_value": 0.0, "equation": {"rhs": "-w * x"}},
        },
        "output": ["x"],
    },
    "integration": {"method": "rk4", "step_size": 1.0, "duration": 4.0, "transient_time": 0.0, "unit": "ms"},
}
"""A rotor at the rate `w`, the experiment the recipes below vary."""


def _rotor(w, **slots) -> str:
    """The rotor's recipe with its rate declared as *w* and the top-level *slots* added."""
    spec = copy.deepcopy(ROTOR)
    spec["dynamics"]["parameters"]["w"] = w
    return yaml.safe_dump({**spec, **slots}, sort_keys=False)


BIDS = _rotor(
    {"value": 0.0628},
    network={
        "bids_dir": "bids/connectome",
        "structural_measures": ["streamlineCount", "tractLength"],
        "observational_measures": ["BoldCorrelation"],
    },
    observations={"empirical_fc": {"source": ["network.observations.BoldCorrelation"]}},
)
"""An experiment whose network is a BIDS folder beside its recipe and whose observation reads that folder's empirical FC, as Pille2026's fits do."""


def test_a_kit_freezes_the_script_its_frozen_spec_renders(tmp_path):
    """The kit freezes the BIDS network as `network.h5` beside the frozen spec, and the frozen script is the one that spec renders, so it names neither the BIDS folder nor any other path of the authoring machine."""
    study = tmp_path / "study"
    folder = study / "bids" / "connectome"
    folder.mkdir(parents=True)
    weights = np.array([[0.0, 1.0], [1.0, 0.0]])
    for measure, matrix in (("streamlineCount", weights), ("tractLength", 20 * weights), ("BoldCorrelation", 0.5 * weights)):
        np.savetxt(folder / f"atlas-Probe_meas-{measure}_relmat.dense.tsv", matrix, delimiter="\t")
    (study / "exp.yaml").write_text(BIDS, encoding="utf-8")
    kit = tmp_path / "kit"
    _emit(study / "exp.yaml", kit)
    script = (kit / "scripts" / "1.py").read_text(encoding="utf-8")
    assert "from_bids(" not in script
    assert str(tmp_path.resolve()) not in script
    assert script == SimulationExperiment.from_file(str(kit / "spec" / "1" / "experiment.yaml")).render("tvboptim")


SOURCED = _rotor({"source": "data/w.h5", "measure": "w"})
"""An experiment whose parameter is read from a file beside its recipe, as Schirner2023's oracle reads the deposited tuned values."""


def _write_w(path, value=0.0628):
    """An HDF5 file holding the parameter `w` at *path*."""
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("w", data=np.array([value]))


def test_a_kit_carries_a_sourced_parameter_where_its_frozen_spec_reads_it(tmp_path, monkeypatch):
    """The file travels once, into the kit's `constants/` under its own name, and the frozen spec keeps the declared `source`, which a run from the kit root resolves to that copy, so the script that spec renders is frozen."""
    study = tmp_path / "study"
    _write_w(study / "data" / "w.h5")
    (study / "exp.yaml").write_text(SOURCED, encoding="utf-8")
    kit = tmp_path / "kit"
    _emit(study / "exp.yaml", kit)
    frozen = kit / "spec" / "1" / "experiment.yaml"
    assert yaml.safe_load(frozen.read_text())["dynamics"]["parameters"]["w"]["source"] == "data/w.h5"
    assert [p.relative_to(kit).as_posix() for p in kit.rglob("w.h5")] == ["constants/w.h5"]
    assert (kit / "constants" / "w.h5").read_bytes() == (study / "data" / "w.h5").read_bytes()
    assert (kit / "scripts" / "1.py").is_file()
    monkeypatch.chdir(kit)
    assert "_load_param(" in SimulationExperiment.from_file(str(frozen)).render("tvboptim")


def test_a_sourced_parameter_named_as_a_file_of_the_frozen_spec_keeps_its_own_bytes(tmp_path):
    """A parameter file named as the frozen connectome's companion, `network.h5`, is staged in `constants/`, and the companion beside the frozen spec stays the network's, so the script renders the value the file holds."""
    study = tmp_path / "study"
    _write_w(study / "data" / "network.h5")
    spec = copy.deepcopy(SPEC)
    spec["dynamics"]["parameters"]["omega"] = {"source": "data/network.h5", "measure": "w"}
    (study / "exp.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    exp = SimulationExperiment.from_file(str(study / "exp.yaml"))
    exp.network.set_matrix("weight", WEIGHTS)
    exp.network.set_matrix("length", 40.0 * (WEIGHTS > 0))
    kit = tmp_path / "kit"
    _freeze(exp, kit / "spec" / "1" / "experiment.yaml", kit)
    assert (kit / "constants" / "network.h5").read_bytes() == (study / "data" / "network.h5").read_bytes()
    frozen = SimulationExperiment.from_file(str(kit / "spec" / "1" / "experiment.yaml"))
    np.testing.assert_array_equal(frozen.network.matrix("weight", format="dense"), WEIGHTS)


def test_a_sourced_parameter_of_an_experiment_built_in_python_is_read_from_the_working_directory(tmp_path, monkeypatch):
    """An experiment loaded from no file reads a relative `source` from the working directory, so the kit stages the file found there."""
    monkeypatch.chdir(tmp_path)
    _write_w(tmp_path / "data" / "w.h5")
    _freeze(SimulationExperiment(**yaml.safe_load(SOURCED)), tmp_path / "kit" / "spec" / "1.yaml", tmp_path / "kit")
    assert (tmp_path / "kit" / "constants" / "w.h5").read_bytes() == (tmp_path / "data" / "w.h5").read_bytes()


def test_a_kit_whose_spec_did_not_freeze_freezes_no_script(tmp_path, monkeypatch):
    """A spec the freeze could not write leaves the kit to run the authoring spec, so no script is rendered, not even from a spec an earlier emission left under the same name."""
    study = tmp_path / "study"
    _write_w(study / "data" / "w.h5")
    (study / "exp.yaml").write_text(SOURCED, encoding="utf-8")
    kit = tmp_path / "kit"
    _emit(study / "exp.yaml", kit, "slurm")
    (script,) = (kit / "scripts").iterdir()
    script.unlink()

    def fail(*_args, **_kwargs):
        raise RuntimeError("no snapshot")

    monkeypatch.setattr("tvbo.run.workflow.kit.slurm.freeze_experiment_spec", fail)
    assert "could not snapshot YAML spec: no snapshot" in _emit(study / "exp.yaml", kit, "slurm").output
    assert not script.exists()


def test_a_deliberate_abort_while_staging_a_script_s_artifacts_stops_the_kit(tmp_path, monkeypatch):
    """Staging that refuses two artifacts under one name aborts the emission."""
    monkeypatch.setattr(
        "tvbo.run.workflow.kit.frozen.bundle_script_artifacts",
        lambda *_: (_ for _ in ()).throw(StudyRunError("two artifacts")),
    )
    with pytest.raises(StudyRunError):
        _freeze(_experiment("infinite-speed"), tmp_path / "spec" / "1.yaml", tmp_path)
