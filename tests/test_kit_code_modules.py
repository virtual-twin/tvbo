"""A kit's lone-experiment and analysis runs that read a ``used:`` transform import the study's figure ``code_modules`` first, as a whole-study run does.

A ``used:`` transform is registered by a module a figure names in ``code_modules``. A whole-study run imports those modules before its experiments; a Snakemake kit runs each experiment from its frozen spec and each analysis from its frozen study, neither of which carries figures, so the rule of each one that reads a transform hands the run the modules the kit carries. A rule that reads none keeps its shell line as it was.
"""

from __future__ import annotations

import re
import shlex
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from typer.testing import CliRunner

from tvbo.adapters import bsplot
from tvbo.cli import app

TRANSFORM = "_kit_code_module_endpoint"

STUDY = f"""tvbo_class: tvbo:SimulationStudy
key: KitModules
title: A kit experiment reading a transform its study's figure code registers
experiments:
  - id: 1
    label: source
    dynamics:
      name: Decay
      state_variables:
        x: {{equation: {{rhs: "-k * x"}}}}
      parameters:
        k: {{value: 2.0}}
    integration: {{duration: 10.0, step_size: 0.1}}
  - id: 2
    label: reader
    dynamics:
      name: Decay
      state_variables:
        x: {{equation: {{rhs: "-k * x"}}}}
      parameters:
        k: {{value: 2.0}}
    integration: {{duration: 10.0, step_size: 0.1}}
    explorations:
      sweep:
        name: sweep
        space:
          Decay.k:
            parameter: Decay.k
            builder:
              callable: {{module: kit_builders, name: rates}}
              arguments:
                xi:
                  name: xi
                  used: {{experiment: 1, output: xi, transform: {TRANSFORM}, reconcile: none}}
  - id: 3
    label: plain
    dynamics:
      name: Decay
      state_variables:
        x: {{equation: {{rhs: "-k * x"}}}}
      parameters:
        k: {{value: 2.0}}
    integration: {{duration: 10.0, step_size: 0.1}}
analyses:
  - name: endpoint
    callable: {{module: kit_builders, name: keep}}
    arguments:
      xi: {{used: {{experiment: 1, output: xi, transform: {TRANSFORM}}}}}
  - name: plain
    callable: {{module: kit_builders, name: keep}}
    arguments:
      xi: {{used: {{experiment: 1, output: xi}}}}
figures:
  - name: fig-01_desc-source
    code_modules: [kit_figs]
    layout: a
    panels:
      a:
        kind: cartesian
        layers:
          - used: {{experiment: 1, output: integration}}
            encoding: {{x: time, y: x}}
"""

FIGS = f'''"""The figure code of the kit study, registering the transform its experiment reads."""

from tvbo.adapters import bsplot


@bsplot.register_transform("{TRANSFORM}")
def endpoint(da):
    return da.isel({{da.dims[0]: -1}})
'''

BUILDERS = '''"""The exploration builder and the analysis of the kit study."""

import numpy as np


def rates(xi):
    return np.asarray(xi)


def keep(xi):
    return {"xi": np.asarray(xi)}
'''


class _Resolved(Exception):
    """Raised by the stand-in backend once the bindings resolved, so the run stops before it simulates."""


CODE = {
    "kit_figs.py": FIGS,
    "kit_builders.py": BUILDERS,
    "kit_reach.py": "import sys\nfrom pathlib import Path\n\nsys.path.insert(0, str(Path(__file__).parent / 'late'))\n",
    "late/kit_zlate.py": "",
    "kit_pkg/__init__.py": "",
    "kit_pkg/figs.py": "",
    "kit_figpkg/__init__.py": FIGS,
    "_kit_broken_figs.py": "raise RuntimeError('broken figure code')\n",
}
"""The study's code: its figure module and builders, a module that makes another (``kit_zlate``) importable only once it is imported itself, a module inside a package, a figure package, and a module that raises on import."""

STUDY_MODULES = ("kit_figs", "kit_builders", "kit_reach", "kit_zlate", "kit_pkg", "kit_pkg.figs", "kit_figpkg", "_kit_marker")


def _write_study(tmp_path: Path, study: str) -> str:
    """Write *study* with its :data:`CODE` under ``tmp_path/study``; return the spec's path."""
    root = tmp_path / "study"
    for name, text in CODE.items():
        (root / "code" / name).parent.mkdir(parents=True, exist_ok=True)
        (root / "code" / name).write_text(text, encoding="utf-8")
    (root / "KitModules.yaml").write_text(study, encoding="utf-8")
    return str(root / "KitModules.yaml")


def _emit(tmp_path: Path, study: str, *flags: str):
    """Run ``tvbo workflow snakemake`` on *study* (:func:`_write_study`) into ``tmp_path/kit``."""
    spec = _write_study(tmp_path, study)
    made = CliRunner().invoke(app, ["workflow", "snakemake", spec, "--backend", "jax", "-o", str(tmp_path / "kit"), *flags])
    assert made.exit_code == 0, made.output
    return made


@pytest.fixture(autouse=True)
def _forget_study_code():
    """Unload the study's modules and its transform and restore ``sys.path`` once a test ends, since emitting a kit or loading the study imports them into this process."""
    path = list(sys.path)
    yield
    sys.path[:] = path
    for name in STUDY_MODULES:
        sys.modules.pop(name, None)
    bsplot.TRANSFORMS.pop(TRANSFORM, None)


def _rule(snakefile: str, rule: str) -> str:
    """The text of *rule* in *snakefile*, up to the next rule."""
    return re.search(rf"^rule {rule}:\n(.*?)(?=^rule |\Z)", snakefile, re.S | re.M).group(1)


@pytest.fixture
def kit(tmp_path) -> Path:
    """The study's Snakemake kit, with the result of experiment 1 where the kit's run reads it."""
    _emit(tmp_path, STUDY)
    out = tmp_path / "kit"
    results = out / "derivatives" / "tvbo" / "1"
    results.mkdir(parents=True)
    xi = xr.Dataset({"observation__xi": (("branch_point", "node"), np.array([[1.0], [3.0]]))}, coords={"node": ["n0"]})
    xi.to_netcdf(results / "exp-1_model-Decay_result.h5", engine="h5netcdf")
    return out


def _run_args(snakefile: str, rule: str, rendered: str = "") -> list[str]:
    """The ``tvbo run`` arguments of *rule*'s shell as the kit passes them, ``$RENDERED`` spelled as *rendered* (empty in spec mode, ``--rendered <script>`` under ``TVBO_CODE_SOURCE=frozen``) and the output directory spelled out."""
    shell = "".join(re.findall(r'^\s*"(.*)"\s*$', _rule(snakefile, rule).split("shell:")[1], re.M))
    command = (
        shell.split("tvbo run ", 1)[1].replace("$RENDERED", rendered).replace("$(dirname {output})", "derivatives/tvbo/2")
    )
    return ["run", *shlex.split(command)]


def _as_on_a_node(kit: Path, monkeypatch) -> None:
    """Run from *kit* with its ``code/`` importable, as each rule's ``PYTHONPATH`` makes it, and with neither the figure module nor its transform loaded yet."""
    monkeypatch.setattr(bsplot, "TRANSFORMS", {k: v for k, v in bsplot.TRANSFORMS.items() if k != TRANSFORM})
    monkeypatch.delitem(sys.modules, "kit_figs", raising=False)
    monkeypatch.syspath_prepend(str(kit / "code"))
    monkeypatch.chdir(kit)


@pytest.mark.parametrize("mode", ["spec", "frozen"])
def test_a_kit_experiment_run_resolves_a_transform_its_study_figure_code_registers(kit, monkeypatch, mode):
    """In both of the rule's code sources: the frozen script replaces only the generated backend code, and the bindings resolve on the Python side either way."""
    from tvbo.classes.experiment import SimulationExperiment

    resolved = []

    def resolve_then_stop(self, format=None, results_root=None, rendered_code=None, **kwargs):
        resolved.append((rendered_code is not None, self._resolve_builder_datarefs(results_root)))
        raise _Resolved

    monkeypatch.setattr(SimulationExperiment, "run", resolve_then_stop)
    _as_on_a_node(kit, monkeypatch)
    rendered = "--rendered scripts/2.py" if mode == "frozen" else ""
    if mode == "frozen":
        (kit / "scripts").mkdir(exist_ok=True)
        (kit / "scripts" / "2.py").write_text("# the frozen backend script\n", encoding="utf-8")

    ran = CliRunner().invoke(app, _run_args((kit / "Snakefile").read_text(), "KitModules_exp_2", rendered))

    assert isinstance(ran.exception, _Resolved), ran.output
    ((frozen, data),) = resolved
    assert frozen is (mode == "frozen")
    np.testing.assert_array_equal(data["Decay.k::xi"], [3.0])


def test_a_kit_analysis_run_resolves_a_transform_its_study_figure_code_registers(kit, monkeypatch):
    _as_on_a_node(kit, monkeypatch)

    ran = CliRunner().invoke(app, _run_args((kit / "Snakefile").read_text(), "KitModules_ana_endpoint"))

    assert ran.exit_code == 0, ran.output
    written = xr.open_dataset(kit / "derivatives" / "tvbo" / "ana-endpoint_result.h5", engine="h5netcdf")
    np.testing.assert_array_equal(written["observation__xi"].values, [3.0])


def test_only_the_rules_that_read_a_transform_import_the_figure_code(kit):
    snakefile = (kit / "Snakefile").read_text()
    assert '"tvbo run spec/2/experiment.yaml --code-module kit_figs "' in _rule(snakefile, "KitModules_exp_2")
    assert "--code-module kit_figs --analysis=endpoint " in _rule(snakefile, "KitModules_ana_endpoint")
    for exp in ("1", "3"):
        assert f'"tvbo run spec/{exp}/experiment.yaml "' in _rule(snakefile, f"KitModules_exp_{exp}")
    plain = _rule(snakefile, "KitModules_ana_plain")
    assert '"tvbo run spec/study.yaml --analysis=plain --results-root derivatives/tvbo -o derivatives/tvbo"' in plain
    assert snakefile.count("--code-module") == 2


def test_a_study_whose_figures_name_no_code_module_passes_none(tmp_path):
    _emit(tmp_path, STUDY.replace("    code_modules: [kit_figs]\n", ""))
    assert "--code-module" not in (tmp_path / "kit" / "Snakefile").read_text()


def test_the_stdout_snakefile_runs_the_study_itself_and_passes_none(tmp_path):
    made = _emit(tmp_path, STUDY, "--stdout")
    assert "tvbo run " in made.output
    assert "--code-module" not in made.output


def test_a_figure_module_the_kit_does_not_carry_under_its_own_name_is_not_passed(tmp_path):
    """One that is neither on the code path nor installed, and one inside a package, which lands in ``code/`` as a flat file it does not import as."""
    made = _emit(tmp_path, STUDY.replace("code_modules: [kit_figs]", "code_modules: [kit_figs, _kit_nowhere, kit_pkg.figs]"))
    passed = _rule((tmp_path / "kit" / "Snakefile").read_text(), "KitModules_exp_2")
    assert "--code-module kit_figs " in passed
    assert "_kit_nowhere" not in passed
    assert "kit_pkg" not in passed
    assert "'kit_pkg.figs'" in made.output


def test_a_local_figure_package_is_not_passed_and_is_named(tmp_path):
    """The kit carries no package, and one that is not installed would not import on a node."""
    made = _emit(tmp_path, STUDY.replace("code_modules: [kit_figs]", "code_modules: [kit_figpkg]"))
    assert "--code-module" not in (tmp_path / "kit" / "Snakefile").read_text()
    assert "'kit_figpkg'" in made.output


def test_a_study_reading_no_transform_is_not_warned_about_the_modules_it_would_pass(tmp_path):
    study = STUDY.replace(f", transform: {TRANSFORM}", "").replace(
        "code_modules: [kit_figs]", "code_modules: [kit_figs, kit_pkg.figs]"
    )
    made = _emit(tmp_path, study)
    assert "--code-module" not in (tmp_path / "kit" / "Snakefile").read_text()
    assert "kit_pkg.figs" not in made.output


def test_a_figure_module_the_kit_carries_only_once_another_is_imported_is_passed(tmp_path):
    _emit(tmp_path, STUDY.replace("code_modules: [kit_figs]", "code_modules: [kit_figs, kit_reach, kit_zlate]"))
    assert (tmp_path / "kit" / "code" / "kit_zlate.py").is_file()
    passed = _rule((tmp_path / "kit" / "Snakefile").read_text(), "KitModules_exp_2")
    assert "--code-module kit_figs --code-module kit_reach --code-module kit_zlate " in passed


def test_a_study_run_warns_about_a_figure_module_that_does_not_import_and_goes_on(tmp_path):
    spec = _write_study(tmp_path, STUDY.replace("code_modules: [kit_figs]", "code_modules: [kit_figs, _kit_broken_figs]"))
    results = tmp_path / "results"
    (results / "1").mkdir(parents=True)
    xi = xr.Dataset({"observation__xi": (("branch_point", "node"), np.array([[1.0], [3.0]]))}, coords={"node": ["n0"]})
    xi.to_netcdf(results / "1" / "exp-1_model-Decay_result.h5", engine="h5netcdf")

    ran = CliRunner().invoke(app, ["run", spec, "--analysis", "endpoint", "--results-root", str(results), "-o", str(results)])

    assert ran.exit_code == 0, ran.output
    assert any(
        "'_kit_broken_figs'" in line and "RuntimeError: broken figure code" in line
        for line in ran.output.splitlines()
        if "was not imported" in line
    ), ran.output
    written = xr.open_dataset(results / "ana-endpoint_result.h5", engine="h5netcdf")
    np.testing.assert_array_equal(written["observation__xi"].values, [3.0])


EXPERIMENT = "id: 1\ndynamics:\n  name: Decay\n  state_variables:\n    x: {equation: {rhs: '-x'}}\n"


def test_a_code_module_that_does_not_import_is_warned_about_by_name_and_the_run_goes_on(tmp_path, monkeypatch):
    """A miss that matters surfaces where it matters, as the registry's "is not registered" error naming the transform."""
    from tvbo.run import study as study_run

    (tmp_path / "_kit_raises_on_import.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = tmp_path / "experiment.yaml"
    spec.write_text(EXPERIMENT, encoding="utf-8")
    ran_with = []
    monkeypatch.setattr(study_run, "run_experiment", lambda experiment, *a, **k: ran_with.append(experiment))

    ran = CliRunner().invoke(
        app, ["run", str(spec), "--code-module", "_kit_no_such_module", "--code-module", "_kit_raises_on_import"]
    )

    assert ran.exit_code == 0, ran.output
    assert len(ran_with) == 1
    warned = [line for line in ran.output.splitlines() if "was not imported" in line]
    assert any("'_kit_no_such_module'" in m and "ModuleNotFoundError" in m for m in warned), warned
    assert any("'_kit_raises_on_import'" in m and "RuntimeError: boom" in m for m in warned), warned


def test_a_module_beside_the_interpreter_root_is_not_taken_for_an_installed_one(tmp_path, monkeypatch):
    """A root is a directory, so a sibling whose name merely starts with it is not inside it."""
    from tvbo.cli.workflow import _installed_module

    (tmp_path / "py").mkdir()
    study = tmp_path / "py-study" / "figs.py"
    study.parent.mkdir()
    study.write_text("", encoding="utf-8")
    for root in ("base_prefix", "prefix", "exec_prefix"):
        monkeypatch.setattr(sys, root, str(tmp_path / "py"))
    assert not _installed_module("figs", str(study))
    assert _installed_module("figs", str(tmp_path / "py" / "lib" / "figs.py"))


@pytest.mark.parametrize("branch", ["experiment", "analysis"])
def test_a_malformed_flag_is_refused_before_any_code_module_is_imported(tmp_path, monkeypatch, branch):
    marker = tmp_path / "imported"
    (tmp_path / "_kit_marker.py").write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    if branch == "experiment":
        spec = tmp_path / "experiment.yaml"
        spec.write_text(EXPERIMENT, encoding="utf-8")
        args, flag = [str(spec), "--shard", "bad"], "--shard"
    else:
        args, flag = [_write_study(tmp_path, STUDY), "--analysis", "endpoint", "--pin", "bad"], "--pin"

    ran = CliRunner().invoke(app, ["run", *args, "--code-module", "_kit_marker"])

    assert ran.exit_code == 2, ran.output
    assert flag in ran.output
    assert not marker.exists()


def test_a_code_module_is_refused_on_a_non_local_engine(tmp_path, monkeypatch):
    """The emitted kit decides what its rules import, so the flag would be dropped on the way."""
    from tvbo.cli import run as run_cli

    dispatched = []
    monkeypatch.setattr(run_cli, "_dispatch_to_engine", lambda *a, **k: dispatched.append(k))
    spec = tmp_path / "experiment.yaml"
    spec.write_text(EXPERIMENT, encoding="utf-8")

    ran = CliRunner().invoke(app, ["run", str(spec), "--engine", "slurm", "--code-module", "kit_figs"])

    assert ran.exit_code == 1
    assert "--code-module" in ran.output
    assert dispatched == []


def test_a_code_module_is_refused_on_a_study_of_studies(tmp_path, monkeypatch):
    """Each nested study imports its own figures' code_modules, so one named for the whole tree would be dropped."""
    from types import SimpleNamespace

    monkeypatch.setattr("tvbo.cli._common.resolve_spec", lambda spec: ("study", SimpleNamespace(studies=["nested"])))
    ran = CliRunner().invoke(app, ["run", str(tmp_path / "Tree.yaml"), "--code-module", "kit_figs"])
    assert ran.exit_code == 1
    assert "nests studies" in ran.output and "--code-module" in ran.output
