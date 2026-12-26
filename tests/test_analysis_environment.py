"""A study analysis whose library calls run in the software environment it declares (``Analysis.environment``), the form a comparator released as a package for an interpreter of its own takes.

The toy comparator stands in for FastDMF: an installed package, in a throwaway venv under the study's ``sourcedata/``, whose first call builds a parameter mapping from a connectome and whose second runs on that mapping, so a value that is no array passes from one call to the next.
"""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

from tvbo.run.analysis.container import container_path
from tvbo.run.analysis.digests import source_digests
from tvbo.run.analysis.execute import run_analysis
from tvbo.specify.datamodel import Analysis, ProcedureStep
from tvbo.specify.sources import result_records

TOY = """\
import numpy as np


def make_params(C, scale=1.0, log=None):
    if log:
        open(log, "a").write("params\\n")
    return {"C": np.asarray(C), "scale": float(scale)}


def run(params, steps, mode="rate", log=None):
    if log:
        open(log, "a").write("run\\n")
    out = np.repeat(params["C"].sum(axis=1, keepdims=True) * params["scale"], int(steps), axis=1)
    return out if mode == "rate" else -out


def summary(x):
    return {"mean": np.asarray(x).mean(axis=0), "peak": np.asarray(x).max()}
"""

ENVIRONMENT = {"name": "toy-env", "environment_type": "venv", "dataLocation": "sourcedata/toy-env"}


@pytest.fixture(scope="module")
def bare_venv(tmp_path_factory):
    """A venv holding numpy alone, linked from this interpreter's, as a comparator's environment holds its own."""
    root = tmp_path_factory.mktemp("venv") / "env"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(root)], check=True)
    (next(root.glob("lib/python*/site-packages")) / "numpy").symlink_to(Path(np.__file__).parent)
    return root


def _install(prefix: Path, version: str = "1.0") -> None:
    """The toy comparator installed into the environment at *prefix*, with the file record pip keeps of it."""
    site = next(prefix.glob("lib/python*/site-packages"))
    (site / "toycomp").mkdir(exist_ok=True)
    (site / "toycomp" / "__init__.py").write_text(TOY + f"\nVERSION = {version!r}\n")
    for old in site.glob("toycomp-*.dist-info"):
        shutil.rmtree(old)
    record = site / f"toycomp-{version}.dist-info"
    record.mkdir()
    (record / "RECORD").write_text(f"toycomp/__init__.py,sha256={version},1\n")


@pytest.fixture
def study(tmp_path, bare_venv):
    """A study root with the toy comparator's environment under `sourcedata/`, a call log beside it, and a container `source` holding the connectome `w`."""
    root = tmp_path / "Toy2000"
    root.mkdir()
    (root / "Toy2000.yaml").write_text("tvbo_class: tvbo:SimulationStudy\ncitekey: Toy2000\n")
    shutil.copytree(bare_venv, root / "sourcedata" / "toy-env", symlinks=True)
    _install(root / "sourcedata" / "toy-env")
    (tmp_path / "log.txt").write_text("")
    path = container_path("source", root / "derivatives" / "tvbo")
    path.parent.mkdir(parents=True)
    w = xr.DataArray(np.arange(4.0).reshape(2, 2), dims=["target", "source"])
    xr.Dataset({"observation__w": w}).to_netcdf(path, engine="h5netcdf")
    return root


def _log(root) -> Path:
    return root.parent / "log.txt"


def _call(module, name, arguments, **step):
    """A `call` step of *module*.*name* with *arguments*."""
    return {"type": "call", "callable": {"module": module, "name": name}, "arguments": arguments, **step}


def _steps(root, **changes):
    """The toy comparator's two chained calls, with *changes* set."""
    log = str(_log(root))
    return {
        "params": _call("toycomp", "make_params", {"C": {"of": "weights"}, "scale": 2.0, "log": log}),
        "activity": _call(
            "toycomp", "run", {"params": {"of": "params"}, "steps": {"of": "steps"}, "mode": {"of": "mode"}, "log": log}
        ),
    } | changes


OUTPUT = {"total": _call("numpy", "sum", {"a": {"of": "activity"}, "axis": 1}, dims=["node"])}

ARGUMENTS = {"weights": {"used": {"analysis": "source", "output": "w"}}, "steps": {"value": 3}, "mode": {"value": "rate"}}


def _analysis(root, timing=None, steps=None, output=None, arguments=None, environment=None, **extra):
    """The toy comparator as an analysis run in its environment."""
    return Analysis(
        name="comparator",
        environment=environment or ENVIRONMENT,
        execution={"timing": timing} if timing else None,
        procedure={"steps": steps or _steps(root), "output": output or OUTPUT},
        arguments=ARGUMENTS if arguments is None else arguments,
        **extra,
    )


def _run(analysis, root):
    path = run_analysis(analysis, root / "derivatives" / "tvbo", source_dir=root)
    return xr.load_dataset(path, engine="h5netcdf"), path


def test_chained_library_calls_run_in_the_declared_environment(study):
    """The driver runs in the venv's interpreter, where alone the comparator is installed; the parameter mapping passes from one call to the next unstored, and the output is stored under its declared dims."""
    ds, path = _run(_analysis(study), study)
    np.testing.assert_array_equal(ds["observation__total"].values, [6.0, 30.0])
    assert ds["observation__total"].dims == ("node",)
    assert sorted(v for v in ds.data_vars) == ["observation__total"]
    assert _log(study).read_text() == "params\nrun\n"
    record = yaml.safe_load(result_records.sidecar_path(path).read_text())
    assert record["environment"] == {"environment_type": "venv", "dataLocation": str(study / "sourcedata" / "toy-env")}
    assert record["procedure"]["steps"]["activity"]["callable"] == "toycomp.run"


def test_a_timed_environment_run_times_each_call_inside_one_process(study):
    """Under `execution.timing` the driver evaluates every call warmup + repeats times in one process, and the record has one part per call and the process's peak."""
    ds, _ = _run(_analysis(study, timing={"warmup": 1, "repeats": 2}), study)
    assert _log(study).read_text() == "params\nrun\n" * 3
    parts = ds["observation__timing__part_wall_time"]
    assert list(parts["part"].values) == ["params", "activity", "total"] and parts.sizes["evaluation"] == 2
    assert ds["observation__timing__wall_time"].dims == ("evaluation",)
    assert float(ds["observation__timing__peak_memory"]) > 0
    assert float(ds["observation__timing__finite"]) == 1.0
    assert "observation__timing__device_peak_memory" not in ds


def test_a_swept_environment_run_starts_one_process_per_cell(study):
    """An analysis's `explorations` over an argument the calls read run the driver once per value and stack outputs and timing along the axis."""
    sweep = {"space": {"arguments.mode": {"parameter": "arguments.mode", "explored_values": ["rate", "bold"]}}}
    analysis = _analysis(study, timing={"repeats": 1}, explorations={"modes": sweep})
    ds, _ = _run(analysis, study)
    np.testing.assert_array_equal(ds["observation__total"].sel(mode="bold").values, [-6.0, -30.0])
    assert ds["observation__timing__wall_time"].dims == ("mode", "evaluation")


def test_one_callable_runs_in_the_environment_and_stores_its_mapping(study):
    """An analysis with one `callable` in an environment passes it every argument and stores a returned mapping as one array per entry."""
    analysis = Analysis(
        name="summary",
        environment=ENVIRONMENT,
        callable={"module": "toycomp", "name": "summary"},
        arguments={"x": ARGUMENTS["weights"]},
    )
    ds, _ = _run(analysis, study)
    np.testing.assert_array_equal(ds["observation__mean"].values, [1.0, 2.0])
    assert float(ds["observation__peak"]) == 3.0


def test_calls_without_an_environment_run_in_this_process(study, monkeypatch):
    """A procedure of library calls with no environment calls them here, beside equation steps over the same names."""
    package = study / "inprocess"
    (package / "toycomp").mkdir(parents=True)
    (package / "toycomp" / "__init__.py").write_text(TOY)
    monkeypatch.syspath_prepend(str(package))
    monkeypatch.delitem(sys.modules, "toycomp", raising=False)
    output = OUTPUT | {"scaled": {"equation": {"rhs": "weights * 2"}}}
    analysis = Analysis(
        name="comparator",
        execution={"backend": "tvboptim"},
        procedure={"steps": _steps(study), "output": output},
        arguments=ARGUMENTS,
    )
    ds, _ = _run(analysis, study)
    np.testing.assert_array_equal(ds["observation__total"].values, [6.0, 30.0])
    np.testing.assert_array_equal(ds["observation__scaled"].values, 2 * np.arange(4.0).reshape(2, 2))


def _stale(analysis, root):
    from tvbo.run.study_manifest import stale_or_missing_analyses

    inventory = SimpleNamespace(analyses=[analysis], datasets=None)
    return stale_or_missing_analyses(inventory, root / "derivatives" / "tvbo", root / "Toy2000.yaml")


@pytest.mark.parametrize("edit", ["reinstall", "path-file", "path-file-folder", "editable-project"])
def test_an_environment_run_is_stale_once_the_environment_changes(study, edit):
    """What the environment runs enters the staleness digest, which names it: a reinstalled distribution's file record, a new path file, the files of a folder a path file adds, and the project of an editable install."""
    prefix = study / "sourcedata" / "toy-env"
    site = next(prefix.glob("lib/python*/site-packages"))
    lib, project = study / "sourcedata" / "lib", study / "sourcedata" / "project"
    for folder in (lib, project):
        folder.mkdir()
        (folder / "extra.py").write_text("X = 1\n")
    (site / "lib.pth").write_text(f"{lib}\n")
    (site / "dev-1.0.dist-info").mkdir()
    (site / "dev-1.0.dist-info" / "direct_url.json").write_text(
        f'{{"url": "file://{project}", "dir_info": {{"editable": true}}}}'
    )
    analysis = _analysis(study)
    _run(analysis, study)
    assert _stale(analysis, study) == []
    {
        "reinstall": lambda: _install(prefix, "1.1"),
        "path-file": lambda: (site / "extra.pth").write_text(str(study) + "\n"),
        "path-file-folder": lambda: (lib / "extra.py").write_text("X = 2\n"),
        "editable-project": lambda: (project / "extra.py").write_text("X = 2\n"),
    }[edit]()
    assert _stale(analysis, study) == [
        "comparator: its source environment changed since its container was written (not re-run since)"
    ]


def test_a_file_in_site_packages_edited_by_hand_is_no_change(study):
    """Inside `site-packages` an environment is digested by its distributions' file records alone, so a file edited there by hand, its record unchanged, leaves the container current; reinstalling it is the change the digest sees."""
    analysis = _analysis(study)
    _run(analysis, study)
    site = next((study / "sourcedata" / "toy-env").glob("lib/python*/site-packages"))
    (site / "toycomp" / "__init__.py").write_text((site / "toycomp" / "__init__.py").read_text() + "\n# edited\n")
    assert _stale(analysis, study) == []


def test_an_image_named_by_a_tag_alone_cannot_be_told_unchanged(study):
    """A docker image pinned to its content (`@sha256:`) is digested by that reference; one named by a tag alone has no digest, and the staleness check says so rather than calling it unchanged."""
    pinned = Analysis(
        name="pinned", environment={"name": "d", "environment_type": "docker", "container_image": "python@sha256:abc"}
    )
    tagged = Analysis(name="tagged", environment={"name": "d", "environment_type": "docker", "container_image": "python:3.12"})
    assert source_digests(pinned, study)["environment"]
    assert source_digests(tagged, study) == {"environment": None}
    path = container_path("tagged", study / "derivatives" / "tvbo")
    xr.Dataset({"observation__x": xr.DataArray(1.0)}).to_netcdf(path, engine="h5netcdf")
    result_records.sidecar_path(path).write_text("declaration_digest: abc\n")
    assert _stale(tagged, study) == [
        "tagged: its source environment is named by a tag, not pinned to its content (`@sha256:`), so whether it changed cannot be told"
    ]


TIMED = """\
import time


class Pending:
    def __init__(self):
        self.ready = False

    def block_until_ready(self):
        time.sleep(0.2)
        self.ready = True
        return self

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        assert self.ready, "read before it was ready"
        return np.ones(2)


def dispatch():
    return Pending()


def pair():
    return Pending(), Pending()
"""


def test_a_call_is_timed_until_what_it_returned_is_ready(study):
    """A call that returns an array still being computed, as JAX dispatches its work, is timed until the array is ready, which nothing is imported to tell, and anything that converts to an array is an output."""
    site = next((study / "sourcedata" / "toy-env").glob("lib/python*/site-packages"))
    (site / "pending.py").write_text(TIMED)
    analysis = Analysis(
        name="async",
        environment=ENVIRONMENT,
        execution={"timing": {"warmup": 0, "repeats": 1}},
        procedure={"steps": {}, "output": {"o": _call("pending", "dispatch", {}, dims=["i"])}},
    )
    ds, _ = _run(analysis, study)
    assert float(ds["observation__timing__part_wall_time"].sel(part="o")[0]) >= 0.2
    np.testing.assert_array_equal(ds["observation__o"].values, [1.0, 1.0])
    analysis.procedure.output["o"] = ProcedureStep(**_call("pending", "pair", {}, dims=["i"]), name="o")
    with pytest.raises(RuntimeError, match="the output 'o' is a tuple, not an array or a mapping of arrays"):
        _run(analysis, study)


def test_an_environment_run_states_the_baseline_of_its_driver(study):
    """The baseline is the driver's peak once its imports and inputs are in, before the first evaluation, beside the peak of its whole run, and both carry the machine."""
    ds, _ = _run(_analysis(study, timing={"warmup": 0, "repeats": 1}), study)
    baseline, peak = ds["observation__timing__baseline_memory"], ds["observation__timing__peak_memory"]
    assert 0 < float(baseline) <= float(peak)
    assert baseline.attrs["host"] and peak.attrs["cpu_model"]


def test_the_peak_is_never_below_the_baseline_the_driver_read(study, monkeypatch):
    """The peak sampled from outside misses what the driver grows after its last sample, so the driver's own high-water mark at its end keeps the peak at or above the baseline it read itself."""
    import tvbo.run.runtimes.environment as environment

    sampled = environment.run_command
    monkeypatch.setattr(environment, "run_command", lambda *args: sampled(*args) and 1)
    ds, _ = _run(_analysis(study, timing={"warmup": 0, "repeats": 1}), study)
    assert 0 < float(ds["observation__timing__baseline_memory"]) <= float(ds["observation__timing__peak_memory"])


@pytest.mark.parametrize(
    "change, error, match",
    [
        (
            lambda a: a.procedure.output.__setitem__("half", ProcedureStep(name="half", equation={"rhs": "activity / 2"})),
            ValueError,
            "declares the equation step `half`",
        ),
        (
            lambda a: a.procedure.steps["params"].arguments.__setitem__(
                "scale", {"used": {"analysis": "source", "output": "w"}}
            ),
            ValueError,
            "argument 'scale': reads a `used:`",
        ),
        (
            lambda a: a.procedure.steps["params"].arguments.__setitem__("C", {"value": "weights"}),
            ValueError,
            "argument 'C': passes the text 'weights', the name of an argument, swept axis or earlier step; read that one with `of: weights`",
        ),
        (
            lambda a: a.procedure.steps["params"].arguments.__setitem__("C", {"of": "weighs"}),
            ValueError,
            "argument 'C': reads `weighs`, which names no argument, swept axis or earlier step",
        ),
        (
            lambda a: a.procedure.steps["params"].arguments.__setitem__("C", {"of": "weights", "value": 1.0}),
            ValueError,
            "argument 'C': declares both of `of` and `value`",
        ),
        (
            lambda a: a.procedure.steps["params"].arguments.__setitem__("dt", {"value": None}),
            ValueError,
            "argument 'dt': declares neither `of` nor a `value`; `value: null` is none, a `None` not being passable",
        ),
        (
            lambda a: setattr(a.procedure.steps["params"], "type", "equation"),
            ValueError,
            "is an equation step and declares `callable`, `arguments`",
        ),
        (
            lambda a: setattr(a.procedure.steps["params"], "equation", {"rhs": "weights"}),
            ValueError,
            "is a `call` step and declares `equation`",
        ),
        (
            lambda a: setattr(a.procedure.steps["params"], "dims", ["x"]),
            ValueError,
            "declares `dims`, which state what a `call` output returns",
        ),
        (
            lambda a: setattr(a.procedure.output["total"], "dims", None),
            ValueError,
            "returns an array of 1 dims where it declares the dims \\[\\]",
        ),
        (
            lambda a: setattr(a.procedure.output["total"], "dims", ["node", "step"]),
            ValueError,
            "an array of 1 dims where it declares",
        ),
        (lambda a: setattr(a, "execution", {"backend": "tvboptim"}), ValueError, "beside an `environment`"),
        (
            lambda a: setattr(a.environment, "dataLocation", "sourcedata/missing-env"),
            FileNotFoundError,
            "missing-env, at none of",
        ),
        (lambda a: setattr(a.environment, "environment_type", None), ValueError, "`environment_type` is unset"),
        (
            lambda a: setattr(a.procedure.steps["params"].callable, "module", "nosuchmodule"),
            RuntimeError,
            "the environment call \\(venv .*toy-env\\) failed with status 1:\n(?s:.*)No module named 'nosuchmodule'",
        ),
        (
            lambda a: a.procedure.output.__setitem__(
                "text", ProcedureStep(name="text", **_call("builtins", "str", {"object": {"of": "weights"}}))
            ),
            RuntimeError,
            "the output 'text' is a str, not an array",
        ),
    ],
    ids=[
        "equation-step",
        "used-in-step",
        "text-equal-to-a-name",
        "misspelt-reference",
        "of-and-value",
        "null-value",
        "explicit-equation-type",
        "equation-in-call",
        "dims-on-a-step",
        "output-without-dims",
        "dims-contradicted",
        "backend",
        "missing-environment",
        "no-type",
        "missing-module",
        "non-array-output",
    ],
)
def test_an_environment_run_that_cannot_hold_is_refused_by_name(study, change, error, match):
    """An equation step, a step argument reading data, text equal to a name in scope, a reference to nothing, a step of the wrong type or with an equation, dims where nothing is stored or missing where an array is, a backend beside the environment, an environment that is not there or has no type, a module the environment lacks, and an output that is no array."""
    analysis = _analysis(study)
    change(analysis)
    with pytest.raises(error, match=match):
        _run(analysis, study)


@pytest.mark.parametrize(
    "extra",
    [{"aggregate": {"over": "node", "type": "mean"}}, {"apply_on_dimension": "node"}],
    ids=["aggregate", "apply-on-dimension"],
)
def test_an_environment_takes_no_mapping_or_reduction_over_an_axis(study, extra):
    """An analysis run in its environment hands its calls their arguments whole in another process, so `aggregate` and `apply_on_dimension` beside it are refused rather than ignored."""
    analysis = Analysis(
        name="one",
        environment=ENVIRONMENT,
        callable={"module": "numpy", "name": "ravel"},
        arguments={"a": ARGUMENTS["weights"]},
        **extra,
    )
    with pytest.raises(ValueError, match=f"runs in its `environment` and declares `{next(iter(extra))}`"):
        _run(analysis, study)


def _gate(root, environment=ENVIRONMENT, output=None, arguments=None):
    """What the native gate reports for a study at *root* whose one analysis is the toy comparator in *environment*, with *output* in place of its own."""
    from tvbo import SimulationStudy
    from tvbo.report.checks import study as study_checks

    analysis = {
        "name": "comparator",
        "environment": environment,
        "procedure": {"steps": _steps(root), "output": output or OUTPUT},
        "arguments": arguments or ARGUMENTS,
    }
    doc = {"tvbo_class": "tvbo:SimulationStudy", "citekey": "Toy2000", "analyses": [analysis]}
    (root / "Toy2000.yaml").write_text(yaml.safe_dump(doc))
    return study_checks.non_native(SimulationStudy.from_file(root / "Toy2000.yaml"), root)


def _environment_lines(lines, kinds=("study environment",)):
    return [line.split(": 1 use(s)")[0] for line in lines if line.startswith(kinds)]


def test_the_native_gate_accepts_a_released_package_in_a_staged_environment(study):
    """Calls into packages the environment under `sourcedata/` has installed are the comparator's, not library callables of the study, and an import hook of the environment's own, as virtualenv installs, is no finding."""
    site = next((study / "sourcedata" / "toy-env").glob("lib/python*/site-packages"))
    (site / "_hook.py").write_text("")
    (site / "_hook.pth").write_text("import _hook\n")
    assert _gate(study) == []


def test_the_native_gate_refuses_an_environment_or_module_of_the_study(study):
    """An environment inside the study but outside `sourcedata/`, and a module its interpreter finds in the study's own code, are the study's code."""
    shutil.copytree(study / "sourcedata" / "toy-env", study / "env", symlinks=True)
    assert _environment_lines(_gate(study, ENVIRONMENT | {"dataLocation": "env"})) == [
        "study environment of comparator runs in the study environment env"
    ]
    site = next((study / "sourcedata" / "toy-env").glob("lib/python*/site-packages"))
    shutil.rmtree(site / "toycomp")
    (study / "code" / "toycomp").mkdir(parents=True)
    (study / "code" / "toycomp" / "__init__.py").write_text(TOY)
    (site / "study-code.pth").write_text(str(study / "code") + "\n")
    assert _environment_lines(_gate(study)) == [
        f"study environment of comparator calls the study module toycomp ({Path('code', 'toycomp', '__init__.py')})"
    ]


@pytest.mark.parametrize(
    "module, name, arguments, files, expected",
    [
        ("builtins", "exec", {"source": "import os"}, [], ["library callable builtins.exec"]),
        ("os", "system", {"command": "python code/fit.py"}, [], ["library callable os.system"]),
        (
            "runpy",
            "run_path",
            {"path_name": "scripts/fit.py"},
            ["scripts/fit.py"],
            ["study environment of comparator passes the study file scripts/fit.py", "library callable runpy.run_path"],
        ),
    ],
    ids=["builtin", "stdlib", "study-file-argument"],
)
def test_the_native_gate_judges_calls_into_the_interpreters_own_library(study, module, name, arguments, files, expected):
    """A call into the interpreter's own library, a builtin or the standard library, is judged as any library callable is, and a string a call step passes that names a file of the study is the study's code."""
    for file in files:
        (study / file).parent.mkdir(parents=True, exist_ok=True)
        (study / file).write_text("X = 1\n")
    output = OUTPUT | {"extra": _call(module, name, arguments | {"x": {"of": "weights"}}, dims=["a"])}
    assert sorted(_environment_lines(_gate(study, output=output), ("study environment", "library callable"))) == sorted(
        expected
    )


def test_the_native_gate_reports_what_it_cannot_judge(study):
    """An environment that is not on this machine, an image whose modules are not looked up, a module lookup that fails, and a path file whose import line runs more than imports, are findings, never passed as native."""
    site = next((study / "sourcedata" / "toy-env").glob("lib/python*/site-packages"))
    missing = _environment_lines(_gate(study, ENVIRONMENT | {"dataLocation": "sourcedata/absent"}))
    assert missing[0].startswith(
        "study environment of comparator is not judged: analysis 'comparator': its environment names sourcedata/absent"
    )
    image = {"name": "d", "environment_type": "docker", "container_image": "python:3.12"}
    assert _environment_lines(_gate(study, image))[0] == (
        "study environment of comparator runs in the image docker://python:3.12, whose modules are not judged"
    )
    (site / "hook.pth").write_text(f"import sys; sys.path.insert(0, {str(study / 'code')!r})\n")
    assert (
        "study environment of comparator has the path file hook.pth, whose `import` line runs code no module lookup sees"
        in _environment_lines(_gate(study))
    )
    (site / "hook.pth").unlink()
    (site / "numpy").unlink()
    (site / "broken.pth").write_text("import nosuchhook\n")
    lines = _environment_lines(_gate(study))
    assert (
        "study environment of comparator has the path file broken.pth, whose `import` line runs code no module lookup sees"
        in lines
    )
    (site / "broken.pth").unlink()
    interpreter = study / "sourcedata" / "toy-env" / "bin" / "python"
    interpreter.unlink()
    interpreter.write_text("#!/bin/sh\necho lookup broke >&2\nexit 1\n")
    interpreter.chmod(0o755)
    lines = _environment_lines(_gate(study))
    assert any(
        line.startswith("study environment of comparator failed to look its modules up in") and "lookup broke" in line
        for line in lines
    ), lines
