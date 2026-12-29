"""A study analysis that runs another framework's released program as a process (``callable.command`` under ``execution.backend: command``), the form a comparator takes.

The toy program stands in for the Pille2026 comparators: an interpreter of its own reading an array the study hands it and writing one back, a container image binding a folder of inputs at a fixed path, a thread count swept over, and the evaluations timed as a run's are.
"""

import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from tvbo.run.analysis import digests
from tvbo.run.analysis.arguments import kwargs_of, reference_context
from tvbo.run.analysis.container import container_path
from tvbo.run.analysis.digests import _file_sha256, _update_with_file, source_digests
from tvbo.run.analysis.execute import run_analysis
from tvbo.specify.datamodel import Analysis
from tvbo.specify.sources import result_records

PROGRAM = """\
import os, sys
import numpy as np
assert not os.listdir("."), "the working directory was not emptied"
with open(sys.argv[3], "a") as log:
    log.write("evaluation\\n")
np.save("y.npy", 2 * np.load(sys.argv[1]) + float(sys.argv[2]))
np.savetxt("total.txt", [float(sys.argv[2])])
"""


@pytest.fixture
def study(tmp_path):
    """A study root with the toy program and its log of evaluations as files, and a container `source` holding the array `w` it doubles."""
    root = tmp_path / "Toy2000"
    (root / "sourcedata").mkdir(parents=True)
    (root / "Toy2000.yaml").write_text("tvbo_class: tvbo:SimulationStudy\ncitekey: Toy2000\n")
    (root / "sourcedata" / "program.py").write_text(PROGRAM)
    (root / "log.txt").write_text("")
    results = root / "derivatives" / "tvbo"
    path = container_path("source", results)
    path.parent.mkdir(parents=True)
    w = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=["node", "time"])
    xr.Dataset({"observation__w": w}).to_netcdf(path, engine="h5netcdf")
    return root


def _arguments(**changes):
    """The toy program's arguments, with *changes* set and those set to ``None`` dropped: the interpreter running it, its file inputs read by `iri`, the array by `used`, and a scalar."""
    arguments = {
        "python": {"value": sys.executable},
        "program": {"used": {"iri": "sourcedata/program.py"}},
        "log": {"used": {"iri": "log.txt"}},
        "w": {"used": {"analysis": "source", "output": "w"}},
        "offset": {"value": 1},
    } | changes
    return {key: value for key, value in arguments.items() if value is not None}


def _command(name="toy", timing=None, argv=None, outputs=None, arguments=None, **command):
    """The toy program as a command analysis, with :func:`_arguments` unless *arguments* are given."""
    return Analysis(
        name=name,
        execution={"backend": "command", **({"timing": timing} if timing else {})},
        callable={
            "name": "toy",
            "command": {
                "argv": argv or ["{python}", "{program}", "{w}", "{offset}", "{log}"],
                "outputs": outputs or {"y": {"file": "y.npy", "dims": ["node", "time"]}, "total": {"file": "total.txt"}},
                **command,
            },
        },
        arguments=_arguments() if arguments is None else arguments,
    )


def _explorations(**axes) -> dict:
    """An ``explorations`` block sweeping each named argument over its values."""
    return {
        "sweep": {
            "space": {f"arguments.{k}": {"parameter": f"arguments.{k}", "explored_values": list(v)} for k, v in axes.items()}
        }
    }


def _run(analysis, root):
    path = run_analysis(analysis, root / "derivatives" / "tvbo", source_dir=root)
    return xr.load_dataset(path, engine="h5netcdf"), path


def test_a_command_reads_its_inputs_and_writes_arrays_the_container_holds(study):
    """A file named by `iri` arrives as its path, an array as a `.npy` file, a scalar as its text; each declared output is read back under its dims."""
    ds, path = _run(_command(), study)
    np.testing.assert_array_equal(ds["observation__y"].values, 2 * np.arange(6.0).reshape(2, 3) + 1)
    assert ds["observation__y"].dims == ("node", "time")
    assert float(ds["observation__total"]) == 1.0
    assert not any(str(v).startswith("observation__timing__") for v in ds.data_vars)
    assert (study / "log.txt").read_text() == "evaluation\n"
    record = yaml.safe_load(result_records.sidecar_path(path).read_text())
    assert record["command"]["name"] == "toy"
    assert record["command"]["argv"] == ["{python}", "{program}", "{w}", "{offset}", "{log}"]
    assert record["command"]["outputs"]["y"] == {"file": "y.npy", "dims": ["node", "time"]}
    assert record["arguments"]["program"] == {"used": {"iri": "sourcedata/program.py"}}


def test_a_timed_command_runs_every_evaluation_from_an_empty_directory_and_stores_a_run_record(study):
    """Under `execution.timing` the process runs warmup + repeats times, each in an emptied working directory, and the record has a run's names, with part `command` and no device memory."""
    ds, _ = _run(_command(timing={"warmup": 2, "repeats": 3}), study)
    assert (study / "log.txt").read_text() == "evaluation\n" * 5
    wall = result_records.output_array(ds, None, "timing__wall_time")
    assert wall.dims == ("evaluation",) and wall.sizes["evaluation"] == 3 and (wall > 0).all()
    assert list(ds["observation__timing__part_wall_time"]["part"].values) == ["command"]
    assert float(ds["observation__timing__finite"]) == 1.0
    assert float(ds["observation__timing__first_call"]) > 0
    assert float(ds["observation__timing__peak_memory"]) > 0
    assert "observation__timing__device_peak_memory" not in ds


def test_a_timed_command_records_a_non_finite_output_rather_than_refusing_it(study):
    """`timing__finite` states whether the last evaluation wrote finite values, as a run's does."""
    ds, _ = _run(_command(timing={"repeats": 1}, arguments=_arguments(offset={"value": "nan"})), study)
    assert float(ds["observation__timing__finite"]) == 0.0


def test_a_swept_argument_stacks_outputs_and_timing_along_its_axis(study):
    """An analysis's `explorations` over a command argument run and time the command once per value, each output and record gaining the axis."""
    analysis = _command(timing={"repeats": 2})
    analysis.explorations = _explorations(offset=[1, 4])
    ds, _ = _run(analysis, study)
    np.testing.assert_array_equal(ds["observation__total"].sel(offset=4).values, 4.0)
    assert ds["observation__timing__wall_time"].dims == ("offset", "evaluation")
    assert (study / "log.txt").read_text() == "evaluation\n" * 6


def test_an_interpreter_that_is_not_there_is_refused_by_name(study):
    """A program path that does not exist, given as a literal or as a file `used:` names, is refused before anything runs."""
    literal = _command(arguments=_arguments(python={"value": str(study / "env" / "bin" / "python")}))
    with pytest.raises(FileNotFoundError, match=r"program .*env/bin/python is not on this machine"):
        _run(literal, study)
    named = _command(arguments=_arguments(python={"used": {"iri": "env/bin/python"}}))
    with pytest.raises(FileNotFoundError, match=r"argument 'python'.*env/bin/python"):
        _run(named, study)
    assert (study / "log.txt").read_text() == ""


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """A stand-in `apptainer` on PATH that logs its argument list and runs what follows the image."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "runtime.txt"
    stub = bin_dir / "apptainer"
    stub.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$@" > {log}\nshift\nwhile [ "$1" = "--bind" ]; do shift 2; done\nshift\nexec "$@"\n'
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return log


def test_a_container_binds_the_paths_its_arguments_name_and_its_declared_mounts(study, runtime):
    """`container` runs the program through the runtime's `exec` with the image, every path `argv` names and the working directory bound at their own path, and the declared `binds` beside them."""
    (study / "image.sif").write_text("")
    (study / "inputs").mkdir()
    arguments = _arguments(image={"used": {"iri": "image.sif"}}, inputs={"used": {"iri": "inputs"}})
    analysis = _command(container="{image}", binds=["{inputs}:/input", "{workdir}:/output"], arguments=arguments)
    ds, _ = _run(analysis, study)
    np.testing.assert_array_equal(ds["observation__y"].values, 2 * np.arange(6.0).reshape(2, 3) + 1)
    argv = runtime.read_text().splitlines()
    assert argv[0] == "exec"
    binds = [argv[i + 1] for i, flag in enumerate(argv) if flag == "--bind"]
    program, inputs = study / "sourcedata" / "program.py", study / "inputs"
    assert f"{program}:{program}" in binds
    assert f"{inputs}:/input" in binds and f"{inputs}:{inputs}" not in binds
    assert any(b.endswith(":/output") and "workdir" in b for b in binds)
    assert argv[argv.index(str(study / "image.sif")) + 1] == sys.executable


def test_a_container_image_or_runtime_that_is_not_there_is_refused(study, runtime, monkeypatch):
    """An image file that is not on the machine, and a machine with neither apptainer nor singularity, are refused naming what is missing."""
    analysis = _command(container="{image}", arguments=_arguments(image={"value": str(study / "missing.sif")}))
    with pytest.raises(FileNotFoundError, match="container image .*missing.sif is not on this machine"):
        _run(analysis, study)
    (study / "image.sif").write_text("")
    analysis = _command(container="{image}", arguments=_arguments(image={"value": str(study / "image.sif")}))
    monkeypatch.setenv("PATH", "")
    with pytest.raises(FileNotFoundError, match="none of apptainer, singularity is installed"):
        _run(analysis, study)


@pytest.mark.parametrize(
    "change, error, match",
    [
        (lambda a: a.callable.command.argv.remove("{log}"), ValueError, "reads no argument named `log`"),
        (lambda a: a.callable.command.argv.append("{absent}"), ValueError, r"reads `\{absent\}`, which names no argument"),
        (lambda a: setattr(a.arguments["offset"], "value", [1, 2]), ValueError, "argument 'offset'.*is a list; sweep"),
        (lambda a: setattr(a.callable.command, "binds", ["{log}:/log"]), ValueError, "declares `binds` and no `container`"),
        (lambda a: setattr(a.callable, "module", "toy"), ValueError, "declared with no `module`"),
        (
            lambda a: a.callable.command.outputs["y"].__setattr__("file", "../y.npy"),
            ValueError,
            "outside the evaluation's working",
        ),
        (
            lambda a: a.callable.command.outputs["y"].__setattr__("file", "z.npy"),
            FileNotFoundError,
            r"wrote no z.npy \(it wrote",
        ),
        (lambda a: a.callable.command.argv.insert(2, "{{oops}}"), RuntimeError, "exited with status 1"),
        (lambda a: a.callable.command.argv.append("{offset:03d}"), ValueError, r"template '\{offset:03d\}'.*format spec"),
        (lambda a: a.callable.command.argv.append("--n={offset!r}"), ValueError, r"template '--n=\{offset!r\}'.*conversion"),
        (lambda a: setattr(a, "apply_on_dimension", "node"), ValueError, "`callable.command:` beside `apply_on_dimension`"),
        (
            lambda a: setattr(a, "aggregate", {"over": "node", "type": "mean"}),
            ValueError,
            "`callable.command:` beside `aggregate`",
        ),
    ],
    ids=[
        "unread",
        "undeclared",
        "list",
        "binds-alone",
        "module",
        "escaping",
        "missing-output",
        "failing",
        "format-spec",
        "conversion",
        "apply-on-dimension",
        "aggregate",
    ],
)
def test_a_command_declaration_that_cannot_hold_is_refused_by_name(study, change, error, match):
    """An argument no placeholder reads, a placeholder naming no argument or formatting its value, a list where one value goes, binds without a container, a module beside the command, an axis to map or reduce it over, an output outside the working directory or never written, and a non-zero exit."""
    analysis = _command()
    change(analysis)
    with pytest.raises(error, match=match):
        _run(analysis, study)


def test_an_argument_named_like_the_working_directory_is_refused(study):
    """`workdir` is the placeholder of the evaluation's working directory."""
    analysis = _command(
        argv=["{python}", "{program}", "{w}", "{offset}", "{log}", "{workdir}"], arguments=_arguments(workdir={"value": "x"})
    )
    with pytest.raises(ValueError, match="argument named `workdir`"):
        _run(analysis, study)


def test_timing_stays_refused_on_an_analysis_that_runs_no_command(study):
    """Only the command backend times an analysis; an in-process callable declaring `execution.timing` is refused by name."""
    analysis = Analysis(
        name="mean",
        execution={"timing": {"repeats": 2}},
        callable={"module": "numpy", "name": "mean"},
        arguments={"a": {"value": 1.0}},
    )
    with pytest.raises(NotImplementedError, match="only an analysis that runs a command"):
        _run(analysis, study)


def test_a_command_under_another_backend_is_refused_naming_the_command_backend(study):
    """A `callable.command` the default renderer meets is not imported as a module."""
    analysis = _command()
    analysis.execution.backend = None
    with pytest.raises(ValueError, match="which `execution.backend: command` runs"):
        _run(analysis, study)


def test_a_linked_interpreter_is_run_by_its_own_path(study):
    """A file reference keeps its links, so a virtual environment's interpreter, a link to its base interpreter, runs as the environment."""
    env = study / "env" / "bin"
    env.mkdir(parents=True)
    (env / "python").symlink_to(sys.executable)
    (study / "sourcedata" / "link.py").write_text(
        "import sys\nopen('link.txt', 'w').write(str(int(sys.argv[1] == sys.argv[2])))\n"
    )
    analysis = _command(
        argv=["{python}", "{program}", "{python}", str(env / "python")],
        outputs={"link": {"file": "link.txt"}},
        arguments={"python": {"used": {"iri": "env/bin/python"}}, "program": {"used": {"iri": "sourcedata/link.py"}}},
    )
    ds, _ = _run(analysis, study)
    assert float(ds["observation__link"]) == 1.0


def test_a_file_reference_takes_no_slicing(study):
    """A `used:` naming a file without `output` reads as its path, so a `sel` or `transform` on it is refused rather than dropped."""
    analysis = _command(arguments=_arguments(log={"used": {"iri": "log.txt", "sel": {"x": 1}}}))
    with pytest.raises(
        ValueError, match="iri .log.txt. declares no `output`, so a command reads it as a path, and sel has no meaning"
    ):
        _run(analysis, study)


def test_a_relative_file_reference_resolves_under_the_study_root(study, monkeypatch):
    """A relative `iri` names a file under the study root, wherever the process runs from."""
    monkeypatch.chdir(Path("/"))
    ds, _ = _run(_command(), study)
    assert float(ds["observation__total"]) == 1.0


ALLOCATE = (
    "import sys, time, numpy as np; a = np.ones(int(sys.argv[1]) * 131072); a += 1; np.save('y.npy', a[:1]); time.sleep(0.5)"
)
"""A program that holds what it allocates past the next reading of its memory (`tvbo.run.timing.SAMPLE_SECONDS`)."""


def test_peak_memory_is_the_largest_evaluation_of_each_cell_alone(study):
    """`timing__peak_memory` is the peak of the cell's own processes, so a small cell timed after a large one does not inherit its peak."""
    (study / "sourcedata" / "allocate.py").write_text(ALLOCATE)
    analysis = _command(
        timing={"warmup": 0, "repeats": 1},
        argv=["{python}", "{program}", "{mb}"],
        outputs={"y": {"file": "y.npy", "dims": ["i"]}},
        arguments={
            "python": {"value": sys.executable},
            "program": {"used": {"iri": "sourcedata/allocate.py"}},
            "mb": {"value": 200},
        },
    )
    analysis.explorations = _explorations(mb=[200, 5])
    ds, _ = _run(analysis, study)
    megabytes = ds["observation__timing__peak_memory"] / 2**20
    assert float(megabytes.sel(mb=200)) > 200
    assert float(megabytes.sel(mb=5)) < 100


def test_an_untimed_command_builds_no_timing_record(study, monkeypatch):
    """Without `execution.timing` the process runs once, and neither the timing record nor a device synchronisation is touched."""
    import jax

    from tvbo.run import timing

    monkeypatch.setattr(timing, "RunTiming", None)
    monkeypatch.setattr(jax, "block_until_ready", None)
    ds, _ = _run(_command(), study)
    assert float(ds["observation__total"]) == 1.0


def _edit(root, kind):
    """Lay out the file input of *kind* under `sourcedata/`, and return its `iri` and an edit that changes what it holds."""
    data = root / "sourcedata"
    if kind == "program":
        return "sourcedata/program.py", lambda: (data / "program.py").write_text(PROGRAM + "# edited\n")
    if kind == "file":
        (data / "data.txt").write_text("a")
        return "sourcedata/data.txt", lambda: (data / "data.txt").write_text("b")
    (data / "inputs").mkdir()
    (data / "inputs" / "a.txt").write_text("a")
    if kind == "folder-content":
        return "sourcedata/inputs", lambda: (data / "inputs" / "a.txt").write_text("b")
    if kind == "folder-listing":
        return "sourcedata/inputs", lambda: (data / "inputs" / "b.txt").write_text("a")
    (data / "current").symlink_to(data / "inputs" / "a.txt")
    return "sourcedata/current", lambda: (data / "inputs" / "a.txt").write_text("b")


@pytest.mark.parametrize("kind", ["program", "file", "folder-content", "folder-listing", "link"])
def test_a_command_is_stale_once_a_file_it_reads_changes(study, kind):
    """A file or folder a command takes as a path is digested by what it holds, a folder by its listing and contents and a link by its target, so editing it marks the analysis stale, naming it, while its declaration stays the same."""
    from types import SimpleNamespace

    from tvbo.run.study.manifest import stale_or_missing_analyses

    iri, edit = _edit(study, kind)
    analysis = _command(
        argv=["{python}", "{program}", "{w}", "{offset}", "{log}", "{extra}"],
        arguments=_arguments(extra={"used": {"iri": iri}}),
    )
    _run(analysis, study)
    inventory = SimpleNamespace(analyses=[analysis], datasets=None)
    results = study / "derivatives" / "tvbo"
    assert stale_or_missing_analyses(inventory, results, study / "Toy2000.yaml") == []
    edit()
    assert stale_or_missing_analyses(inventory, results, study / "Toy2000.yaml") == [
        f"toy: its source {iri} changed since its container was written (not re-run since)"
    ]


def test_a_file_reference_reads_as_a_path_only_where_a_command_takes_it(study):
    """Beside an in-process callable, a `used:` naming a file with no `output` is refused as it is everywhere a container is expected."""
    analysis = Analysis(
        name="mean",
        callable={"module": "numpy", "name": "mean"},
        arguments={"a": {"used": {"iri": "sourcedata/program.py"}}},
    )
    with pytest.raises(FileNotFoundError, match="could not resolve DataRef iri 'sourcedata/program.py' to a container"):
        _run(analysis, study)


def _gate(tmp_path, argv, arguments, files=(), **command):
    """What the native gate reports for a study whose one analysis runs *argv* with *arguments*, *files* laid out under its root."""
    from tvbo import SimulationStudy
    from tvbo.report.checks import study as study_checks

    root = tmp_path / "Cmd2000"
    for name in files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("")
    swept = {key: arg["explored_values"] for key, arg in arguments.items() if "explored_values" in arg}
    analysis = {
        "name": "comparator",
        "execution": {"backend": "command"},
        "callable": {"name": "comparator", "command": {"argv": argv, **command}},
        "arguments": {key: {"value": swept[key][0]} if key in swept else arg for key, arg in arguments.items()},
        **({"explorations": _explorations(**swept)} if swept else {}),
    }
    root.mkdir(parents=True, exist_ok=True)
    doc = {"tvbo_class": "tvbo:SimulationStudy", "citekey": "Cmd2000", "analyses": [analysis]}
    (root / "Cmd2000.yaml").write_text(yaml.safe_dump(doc))
    return study_checks.non_native(SimulationStudy.from_file(root / "Cmd2000.yaml"), root)


PYTHON = {"python": {"value": sys.executable}}


@pytest.mark.parametrize(
    "argv, arguments, files, command, finding",
    [
        (["{python}", "-c", "print(1)"], PYTHON, (), {}, "runs inline code after '-c'"),
        (["julia", "-e", "println(1)"], {}, (), {}, "runs inline code after '-e'"),
        (["node", "--eval", "console.log(1)"], {}, (), {}, "runs inline code after '--eval'"),
        (["bash", "-lc", "echo 1"], {}, (), {}, "runs inline code after '-lc'"),
        (["{python}", "-cprint(1)"], PYTHON, (), {}, "runs inline code after '-cprint(1)'"),
        (["node", "--eval=console.log(1)"], {}, (), {}, "runs inline code after '--eval=console.log(1)'"),
        (["node", "-p", "1+1"], {}, (), {}, "runs inline code after '-p'"),
        (["perl", "-E", "say 1"], {}, (), {}, "runs inline code after '-E'"),
        (["env", "PYTHONHASHSEED=0", "python3.12", "-c", "x = 1"], {}, (), {}, "runs inline code after '-c'"),
        (["{python}", "-W", "ignore", "-c", "x = 1"], PYTHON, (), {}, "runs inline code after '-c'"),
        (["timeout", "10", "python3", "-c", "x = 1"], {}, (), {}, "runs inline code after '-c'"),
        (["uv", "run", "python", "-c", "x = 1"], {}, (), {}, "runs inline code after '-c'"),
        (["conda", "run", "-n", "e", "python", "-c", "x = 1"], {}, (), {}, "runs inline code after '-c'"),
        (["apptainer", "exec", "img.sif", "python", "-c", "x = 1"], {}, (), {}, "runs inline code after '-c'"),
        (["fast_tvb"], {}, (), {"null_argv": ["bash", "-c", "true"]}, "runs inline code after '-c'"),
        (["{python}", "{flag}", "print(1)"], PYTHON | {"flag": {"value": "-c"}}, (), {}, "runs inline code after '-c'"),
        (
            ["{python}", "{flag}", "print(1)"],
            PYTHON | {"flag": {"explored_values": ["-m", "-c"]}},
            (),
            {},
            "runs inline code after '-c'",
        ),
        (
            ["{python}", "{program}"],
            PYTHON | {"program": {"used": {"iri": "code/fit.py"}}},
            ["code/fit.py"],
            {},
            "runs the study file code/fit.py",
        ),
        (["{python}", "scripts/fit.py"], PYTHON, ["scripts/fit.py"], {}, "runs the study file scripts/fit.py"),
        (
            ["{python}", "{program}"],
            PYTHON | {"program": {"value": "scripts/fit.py"}},
            ["scripts/fit.py"],
            {},
            "runs the study file scripts/fit.py",
        ),
        (["{python}", "--script=scripts/fit.py"], PYTHON, ["scripts/fit.py"], {}, "runs the study file scripts/fit.py"),
        (["{python}", "-V"], {"python": {"used": {"iri": "env/bin/python"}}}, (), {}, "runs the study file env/bin/python"),
        (
            ["/run.sh"],
            {"image": {"used": {"iri": "build/image.sif"}}},
            (),
            {"container": "{image}"},
            "runs the study file build/image.sif",
        ),
    ],
    ids=[
        "python-c",
        "julia-e",
        "node-eval",
        "bash-lc",
        "python-c-attached",
        "node-eval-equals",
        "node-p",
        "perl-E",
        "env-python-version",
        "python-option-before-c",
        "timeout-wrapped",
        "uv-run-wrapped",
        "conda-run-wrapped",
        "apptainer-wrapped",
        "null-argv",
        "flag-value",
        "flag-swept",
        "study-code",
        "study-script",
        "study-script-value",
        "study-script-option",
        "study-environment",
        "study-image",
    ],
)
def test_the_native_gate_refuses_a_command_that_runs_inline_or_study_code(tmp_path, argv, arguments, files, command, finding):
    """Code written into the declaration for a code interpreter, in any of the forms its flags take, and a program or path inside the study but outside `sourcedata/`, are the study's own code, whether a literal, a value or a `used:` path names them."""
    found = [line for line in _gate(tmp_path, argv, arguments, files, **command) if line.startswith("study command")]
    assert len(found) == 1 and found[0].startswith(f"study command comparator {finding}:"), found


@pytest.mark.parametrize(
    "argv, arguments, files, command",
    [
        (["{python}", "-m", "fastdmf", "--steps", "{steps}"], PYTHON | {"steps": {"value": 10}}, (), {}),
        (["fast_tvb", "{threads}"], {"threads": {"explored_values": [1, 4]}}, (), {}),
        (
            ["{python}", "{program}", "rate"],
            {"python": {"used": {"iri": "sourcedata/env/bin/python"}}, "program": {"used": {"iri": "sourcedata/run.py"}}},
            ["sourcedata/env/bin/python", "sourcedata/run.py"],
            {},
        ),
        (
            ["/start_simulation.sh", "param_set.txt"],
            {"image": {"used": {"iri": "sourcedata/fast_tvb.sif"}}, "inputs": {"used": {"iri": "sourcedata/input"}}},
            ["sourcedata/fast_tvb.sif"],
            {"container": "{image}", "binds": ["{inputs}:/input"]},
        ),
        (["snakemake", "-c", "4"], {}, (), {}),
        (["grep", "-e", "x", "f"], {}, (), {}),
        (["tool", "-c", "cfg.yaml"], {}, (), {}),
        (["Rscript", "-e", "1"], {}, (), {}),
        (["{python}", "sourcedata/run.py", "-c", "cfg"], PYTHON, ["sourcedata/run.py"], {}),
        (["{python}", "-m", "fastdmf", "-c", "cfg"], PYTHON, (), {}),
        (["bash", "-c", "sourcedata/run.sh"], {}, ["sourcedata/run.sh"], {}),
    ],
    ids=[
        "module",
        "binary-on-path",
        "sourcedata",
        "image-entry-point",
        "snakemake-cores",
        "grep-pattern",
        "tool-config",
        "number",
        "script-option",
        "module-option",
        "staged-file",
    ],
)
def test_the_native_gate_accepts_a_released_program(tmp_path, argv, arguments, files, command):
    """A released package run by module, a binary on PATH, an environment or script staged under `sourcedata/`, and an image's own entry point are the comparator's code, not the study's; a flag of a program that is no code interpreter, a flag followed by a number or an existing file, and a script's own options are no inline code."""
    assert _gate(tmp_path, argv, arguments, files, **command) == []


def _stale(analysis, root):
    from types import SimpleNamespace

    from tvbo.run.study.manifest import stale_or_missing_analyses

    inventory = SimpleNamespace(analyses=[analysis], datasets=None)
    return stale_or_missing_analyses(inventory, root / "derivatives" / "tvbo", root / "Toy2000.yaml")


def test_an_edited_declaration_is_named_as_such_beside_unchanged_sources(study):
    """A command whose sources are unchanged and whose own declaration was edited is stale for its declaration."""
    _run(_command(), study)
    assert _stale(_command(arguments=_arguments(offset={"value": 2})), study) == [
        "toy: analysis declaration changed since its container was written (edited but not re-run)"
    ]


TOYCMD = "open('total.txt', 'w').write('1')\n"


@pytest.fixture
def environment(study):
    """A venv under the study's `sourcedata/` whose interpreter a command runs a package of by module: `toycmd` installed with its file record, `pathcmd` on a folder a path file adds, and `devcmd` installed in editable mode from a project folder an import line of a path file adds, as an import hook would."""
    import subprocess

    prefix = study / "sourcedata" / "env"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(prefix)], check=True)
    site = next(prefix.glob("lib/python*/site-packages"))
    for name, folder in [
        ("toycmd", site),
        ("pathcmd", study / "sourcedata" / "lib"),
        ("devcmd", study / "sourcedata" / "project"),
    ]:
        (folder / name).mkdir(parents=True)
        (folder / name / "__init__.py").write_text("")
        (folder / name / "__main__.py").write_text(TOYCMD)
    (study / "sourcedata" / "lib" / "helper.py").write_text("X = 1\n")
    (site / "toycmd-1.0.dist-info").mkdir()
    (site / "toycmd-1.0.dist-info" / "RECORD").write_text("toycmd/__main__.py,sha256=a,1\n")
    (site / "lib.pth").write_text(f"import os\n{study / 'sourcedata' / 'lib'}\n")
    (site / "__editable__.devcmd-1.0.pth").write_text(
        f"import sys; sys.path.append({str(study / 'sourcedata' / 'project')!r})\n"
    )
    (site / "devcmd-1.0.dist-info").mkdir()
    (site / "devcmd-1.0.dist-info" / "direct_url.json").write_text(
        f'{{"url": "file://{study / "sourcedata" / "project"}", "dir_info": {{"editable": true}}}}'
    )
    return prefix


@pytest.mark.parametrize(
    "module, edit",
    [
        (
            "toycmd",
            lambda site, root: (site / "toycmd-1.0.dist-info" / "RECORD").write_text("toycmd/__main__.py,sha256=b,1\n"),
        ),
        ("pathcmd", lambda site, root: (root / "sourcedata" / "lib" / "pathcmd" / "__main__.py").write_text(TOYCMD + "#\n")),
        ("devcmd", lambda site, root: (root / "sourcedata" / "project" / "devcmd" / "__main__.py").write_text(TOYCMD + "#\n")),
        ("pathcmd", lambda site, root: (root / "sourcedata" / "lib" / "helper.py").write_text("X = 2\n")),
    ],
    ids=["reinstalled", "path-file-folder", "editable-project", "path-file-module"],
)
def test_a_command_run_by_an_environments_interpreter_is_stale_once_the_environment_changes(study, environment, module, edit):
    """A program that is the interpreter of a venv is digested by what that environment runs: a reinstalled distribution's file record, the packages and modules of a folder a path file adds, and the packages of an editable install's project; what running it writes beside the sources (`__pycache__`) is no change."""
    analysis = _command(
        argv=["{python}", "-m", module],
        outputs={"total": {"file": "total.txt"}},
        arguments={"python": {"used": {"iri": "sourcedata/env/bin/python"}}},
    )
    ds, _ = _run(analysis, study)
    assert float(ds["observation__total"]) == 1.0
    assert _stale(analysis, study) == []
    edit(next(environment.glob("lib/python*/site-packages")), study)
    assert _stale(analysis, study) == [
        "toy: its source sourcedata/env/bin/python changed since its container was written (not re-run since)"
    ]


def test_an_environment_is_digested_by_the_packages_and_modules_it_provides_alone(study, environment, monkeypatch):
    """Beside site-packages an environment is digested by the importable code its path-file folders and editable projects provide: their package folders (with an `__init__.py`) and top-level modules, an editable project's limited to the names its `top_level.txt` lists. Data, tooling, version control, nested environments and caches beside them are never read, so an editable install of a large checkout costs its packages alone."""
    lib, project = study / "sourcedata" / "lib", study / "sourcedata" / "project"
    clutter = [
        lib / "data" / "big.bin",
        lib / "dev" / "staging" / "x.py",
        lib / ".venv" / "lib" / "site.py",
        lib / "notes.txt",
        lib / "pathcmd" / ".cache" / "blob",
        project / "dev" / "run.py",
        project / ".git" / "HEAD",
        project / "other" / "__init__.py",
        project / "devcmd" / "__pycache__" / "m.pyc",
        project / "devcmd" / ".DS_Store",
    ]
    for path in clutter:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    site = next(environment.glob("lib/python*/site-packages"))
    (site / "devcmd-1.0.dist-info" / "top_level.txt").write_text("devcmd\n")
    read = []
    original = _file_sha256
    monkeypatch.setattr(digests, "_file_sha256", lambda path, *key: read.append(Path(path)) or original(path, *key))
    analysis = _command(
        argv=["{python}", "-m", "devcmd"],
        outputs={"total": {"file": "total.txt"}},
        arguments={"python": {"used": {"iri": "sourcedata/env/bin/python"}}},
    )
    source_digests(analysis, study)
    assert not set(clutter) & set(read)
    assert {lib / "pathcmd" / "__init__.py", lib / "helper.py", project / "devcmd" / "__main__.py"} <= set(read)


def test_a_file_is_read_once_per_process_for_each_size_and_modification_time(study, monkeypatch):
    """The digest of a file a command takes is computed from its bytes once for each size and modification time it has, so an image every check names is read once, and read again once it changes."""
    reads = []
    original = _update_with_file
    monkeypatch.setattr(digests, "_update_with_file", lambda digest, path: reads.append(path) or original(digest, path))
    _file_sha256.cache_clear()
    analysis = _command()
    first = source_digests(analysis, study)
    assert source_digests(analysis, study) == first
    count = len(reads)
    log = study / "log.txt"
    log.write_text("changed")
    os.utime(log, ns=(log.stat().st_atime_ns, log.stat().st_mtime_ns + 10**9))
    assert source_digests(analysis, study) != first
    assert count == 2 and len(reads) == 3


def test_a_timed_command_names_its_machine_and_records_no_baseline_without_a_null_argv(study):
    """Every timing variable carries the machine as attributes; a command that declares no `null_argv` has no evaluation that imported its code and read its inputs without working, so it records no baseline rather than one its peak less which would hold start-up and input reading."""
    import socket

    ds, _ = _run(_command(timing={"warmup": 0, "repeats": 1}), study)
    for name in ("wall_time", "part_wall_time", "peak_memory"):
        attrs = ds[f"observation__timing__{name}"].attrs
        assert attrs["host"] == socket.gethostname() and attrs["cpu_model"], name
    assert "observation__timing__baseline_memory" not in ds


def test_a_null_argv_is_timed_as_its_own_part_and_kept_out_of_the_wall_time(study):
    """A declared `null_argv` runs the same evaluations as part `null` before the command's, its largest peak is the baseline, and the wall time and first call are the command's alone."""
    analysis = _command(timing={"warmup": 1, "repeats": 2}, null_argv=["{python}", "-c", "pass"])
    ds, _ = _run(analysis, study)
    parts = ds["observation__timing__part_wall_time"]
    assert list(parts["part"].values) == ["null", "command"]
    np.testing.assert_allclose(ds["observation__timing__wall_time"].values, parts.sel(part="command").values)
    assert 0 < float(ds["observation__timing__baseline_memory"]) <= float(ds["observation__timing__peak_memory"])
    assert (study / "log.txt").read_text() == "evaluation\n" * 3


def _as_on_linux(monkeypatch, readings):
    """Have the memory of a process read as on Linux, the first read of each process started from here taking the next of *readings*, with no read after it."""
    from types import SimpleNamespace

    from tvbo.run import timing

    monkeypatch.setattr(timing, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(timing, "high_water_bytes", lambda pid="self": 2**20 if pid == "self" else next(readings))
    monkeypatch.setattr(timing.ProcessPeak, "_sample", lambda self: None)


def test_a_process_that_exits_before_the_sampler_runs_has_a_reading_of_its_own(monkeypatch):
    """The first reading is taken when the process is handed over, so a short one has a reading even when the sampling thread never gets to it, and one never read has no peak rather than the resource usage that counts its parent."""
    from types import SimpleNamespace

    from tvbo.run.timing import ProcessPeak

    _as_on_linux(monkeypatch, iter([2**20, None]))
    parent = SimpleNamespace(ru_maxrss=2**22)
    for expected in (2**20, None):
        peak = ProcessPeak(os.getpid())
        peak.stop()
        assert peak.bytes(parent) == expected


@pytest.mark.parametrize(
    ("null", "command", "baseline", "peak"),
    [([None, 3, 2], [5, None, 4], 3, 5), ([None] * 3, [None] * 3, None, np.nan)],
    ids=["some-read", "none-read"],
)
def test_an_evaluation_whose_memory_was_not_read_counts_for_no_peak(study, monkeypatch, null, command, baseline, peak):
    """The baseline and the peak are the largest of the readings there are: without any, the record has no baseline and its peak is not a number."""
    _as_on_linux(monkeypatch, iter(null + command))
    analysis = _command(timing={"warmup": 1, "repeats": 2}, null_argv=["{python}", "-c", "pass"])
    ds, _ = _run(analysis, study)
    recorded = ds.get("observation__timing__baseline_memory")
    assert (None if recorded is None else float(recorded)) == baseline
    np.testing.assert_equal(float(ds["observation__timing__peak_memory"]), peak)


def test_a_tvbo_run_states_its_peak_before_the_first_evaluation_as_the_baseline(monkeypatch):
    """The first timed run of a process reads its peak before the first evaluation of its first part, so the peak less it is what the evaluations added."""
    from tvbo.run import timing as timing_module

    monkeypatch.setattr(timing_module, "_TIMED_IN_PROCESS", False)
    timing = timing_module.RunTiming(warmup=0, repeats=1)
    timing.run("integration", lambda: np.ones(4_000_000).sum())
    record = timing.record()
    assert 0 < float(record["baseline_memory"]) <= float(record["peak_memory"])
    assert record["baseline_memory"].attrs["host"]


def test_a_tvbo_run_after_another_in_its_process_records_no_baseline_and_says_why(monkeypatch):
    """A process's peak only grows, so after an earlier timed run of the same process the peak less any baseline would not be what the later evaluations added: the later record keeps its peak, records no baseline, and says why in an attribute of the peak; a run measured in processes of its own (a command) is not affected."""
    from tvbo.run import timing as timing_module

    monkeypatch.setattr(timing_module, "_TIMED_IN_PROCESS", False)
    for _ in range(2):
        timing = timing_module.RunTiming(warmup=0, repeats=1)
        timing.run("integration", lambda: np.ones(1000).sum())
        record = timing.record()
    assert "baseline_memory" not in record
    assert "earlier timed run in this process" in record["peak_memory"].attrs["no_baseline_memory"]
    child = timing_module.RunTiming(warmup=0, repeats=1)
    child.run("command", lambda: None)
    assert float(child.record(child_peak_memory=2**20, child_baseline_memory=2**19)["baseline_memory"]) == 2**19


XEON, EPYC = {"cpu_model": "Intel Xeon Gold 6140"}, {"cpu_model": "AMD EPYC 9334", "gpu_model": "NVIDIA H200"}


def _timing_source(root, name, host, machine=XEON):
    path = container_path(name, root / "derivatives" / "tvbo")
    wall = xr.DataArray(np.ones(2), dims=["evaluation"], attrs={"host": host, **machine})
    xr.Dataset({"observation__timing__wall_time": wall}).to_netcdf(path, engine="h5netcdf")


def _reads(*names):
    return [{"used": {"analysis": name, "output": "timing__wall_time"}} for name in names]


def test_timing_records_of_different_machine_classes_are_not_set_side_by_side_across_arguments(study):
    """An analysis refuses timing records of two machine classes, its CPU and GPU models, across its arguments, naming both and the declared stack that compares machines."""
    _timing_source(study, "here", "hpc-cpu-101")
    _timing_source(study, "there", "hpc-gpu-3", EPYC)
    a, b = _reads("here", "there")
    analysis = Analysis(name="ratio", equation={"rhs": "a / b"}, arguments={"a": a, "b": b})
    analysis.execution = {"backend": "tvboptim"}
    with pytest.raises(
        ValueError, match="argument 'a' from Intel Xeon Gold 6140 and argument 'b' from AMD EPYC 9334 / NVIDIA H200.*`stack`"
    ):
        _run(analysis, study)


def test_timing_records_of_one_machine_class_on_different_hosts_are_set_side_by_side(study):
    """Two nodes of one class, or one laptop whose host name changed, are one machine to compare on: the host name is kept as an attribute and never compared."""
    _timing_source(study, "here", "hpc-cpu-101")
    _timing_source(study, "there", "hpc-cpu-217")
    a, b = _reads("here", "there")
    analysis = Analysis(name="ratio", equation={"rhs": "a / b"}, arguments={"a": a, "b": b})
    analysis.execution = {"backend": "tvboptim"}
    ds, _ = _run(analysis, study)
    assert np.allclose(ds["observation__ratio"].values, 1.0)


def test_a_stack_compares_machines_along_its_declared_axis_and_labels_each_entry(study):
    """A `stack` declares the axis its entries differ along, so timing records of different machines stacked on it are a comparison: the stacked array labels each entry with its machine as coordinates on the stacked dims, rather than one machine as attributes."""
    _timing_source(study, "cpu", "hpc-cpu-101")
    _timing_source(study, "gpu", "hpc-gpu-3", EPYC)
    entries = [
        read | {"labels": {"device": device}} for read, device in zip(_reads("cpu", "gpu"), ["cpu", "gpu"], strict=True)
    ]
    analysis = Analysis(
        name="speedup", equation={"rhs": "x.mean()"}, arguments={"x": {"stack": {"dims": ["device"], "entries": entries}}}
    )
    refs = reference_context(study / "derivatives" / "tvbo", source_dir=study)
    x = kwargs_of(analysis, refs)[0]["x"]
    assert (
        x.sel(device="gpu")["cpu_model"].item() == "AMD EPYC 9334" and x.sel(device="gpu")["gpu_model"].item() == "NVIDIA H200"
    )
    assert x.sel(device="cpu")["cpu_model"].item() == "Intel Xeon Gold 6140" and x.sel(device="cpu")["gpu_model"].item() == ""
    assert "cpu_model" not in x.attrs


def test_a_stack_of_one_machine_keeps_it_as_attributes(study):
    """Stacked records of one machine class carry it as attributes, so the stacked argument is still compared with the others."""
    _timing_source(study, "first", "hpc-cpu-101")
    _timing_source(study, "second", "hpc-cpu-217")
    entries = [read | {"labels": {"run": run}} for read, run in zip(_reads("first", "second"), [0, 1], strict=True)]
    analysis = Analysis(
        name="mean", equation={"rhs": "x.mean()"}, arguments={"x": {"stack": {"dims": ["run"], "entries": entries}}}
    )
    refs = reference_context(study / "derivatives" / "tvbo", source_dir=study)
    x = kwargs_of(analysis, refs)[0]["x"]
    assert x.attrs["cpu_model"] == "Intel Xeon Gold 6140" and "cpu_model" not in x.coords


PRINTER = "import sys; print('warming up'); print('loss 0.5 at step 1'); print('loss 0.25 at step 2'); print('noise', file=sys.stderr)"


def _printing(outputs):
    return _command(argv=["{python}", "-c", PRINTER], outputs=outputs, arguments={"python": {"value": sys.executable}})


def test_a_scalar_is_read_from_what_the_command_prints_by_its_declared_pattern(study):
    """`stdout:` is a regular expression; the number its one group captures in the last match of the standard output is the output, a scalar."""
    ds, path = _run(_printing({"loss": {"stdout": r"loss (\S+) at step"}, "step": {"stdout": r"at step (\d+)"}}), study)
    assert float(ds["observation__loss"]) == 0.25 and ds["observation__loss"].dims == ()
    assert float(ds["observation__step"]) == 2.0
    record = yaml.safe_load(result_records.sidecar_path(path).read_text())
    assert record["command"]["outputs"]["loss"] == {"stdout": r"loss (\S+) at step"}


@pytest.mark.parametrize(
    ("output", "match"),
    [
        (
            {"stdout": r"accuracy (\S+)"},
            r"output 'x': the command printed nothing that matches `accuracy \(\\S\+\)` on its standard output",
        ),
        ({"stdout": r"noise (\S+)"}, r"output 'x': the command printed nothing that matches"),
        ({"stdout": r"warming (up)"}, r"output 'x': the pattern `warming \(up\)` captured 'up', which is no number"),
    ],
    ids=["no-match", "stderr-only", "no-number"],
)
def test_a_printed_output_that_cannot_be_read_is_refused_by_name(study, output, match):
    """Standard error is not read, and what a pattern captures is a number."""
    with pytest.raises(ValueError, match=match):
        _run(_printing({"x": output}), study)


@pytest.mark.parametrize(
    ("output", "match"),
    [
        (
            {"stdout": r"(loss) (\S+)"},
            r"output 'x': the pattern `\(loss\) \(\\S\+\)` captures 2 groups; it captures the one number",
        ),
        ({"stdout": r"loss (\S+)", "file": "x.npy"}, r"output 'x': declares `file` and `stdout`; an output is read from one"),
        ({"dims": ["node"]}, r"output 'x': declares neither `file` nor `stdout`"),
        ({"stdout": r"loss (\S+)", "dims": ["node"]}, r"output 'x': declares `dims` beside `stdout`, which reads one number"),
    ],
    ids=["two-groups", "both", "neither", "dims"],
)
def test_an_output_declared_so_it_cannot_be_read_is_refused_before_the_command_runs(study, output, match):
    """A pattern captures one number, and an output is read from a file or from what is printed, never both. The command exits with a failure, so a declaration checked only after the run would be reported as that failure."""
    failing = _command(
        argv=["{python}", "-c", "import sys; sys.exit(3)"],
        outputs={"x": output},
        arguments={"python": {"value": sys.executable}},
    )
    with pytest.raises(ValueError, match=match):
        _run(failing, study)
