"""Julia starts through tvbo from an install it cannot write to, as an apptainer image is, without writing into it or reaching the network.

juliapkg locks its project before every start and Julia writes compiled caches into its first depot, so in a read-only image tvbo starts juliacall from juliapkg's record of what it resolved when the image was built and puts the user's own cache depot in front of the image's (`tvbo.run.runtimes.juliacall._read_only_environment`). The install here is a project holding such a record and a depot, both made read-only.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from tests.test_container_gpu import ENGINES, _experiment, _kit
from tvbo.run.runtimes import juliacall as julia

deps = pytest.importorskip("juliapkg.deps")
STATE = deps.STATE

JULIACALL = tuple(f"PYTHON_JULIACALL_{name}" for name in julia._STARTUP.values())

START = """
import os, subprocess, sys
from tvbo.run.runtimes.juliacall import get_julia
Main = get_julia()[1]
child = "from tvbo.run.runtimes.juliacall import _read_only_environment; print(_read_only_environment())"
print(Main.seval('1 + 1'), Main.seval('first(DEPOT_PATH)'), Main.seval('ENV["JULIA_DEPOT_PATH"]'), sep='\\n')
print(subprocess.run([sys.executable, '-c', child], capture_output=True, text=True, check=True).stdout, end='')
"""
"""A start of Julia through tvbo, printing what Julia computes, the first depot it keeps its caches in, the depots Julia's own children start with, and what a child process adds to the environment it inherits to start its own Julia."""

FAKE_JULIACALL = '''
import os

from juliapkg.state import STATE


class Main:
    """Julia's Main as a juliacall that starts no Julia, in the project juliacall would start it in, recording what else it is asked to evaluate and finding no package Foo."""

    evaluated = []
    project = os.environ.get("PYTHON_JULIACALL_PROJECT") or STATE["project"]

    @classmethod
    def seval(cls, code):
        if code == "Base.active_project()":
            return os.path.join(cls.project, "Project.toml")
        cls.evaluated.append(code)
        raise RuntimeError("ArgumentError: Package Foo not found in current path.")
'''

TVBO_DECLARES = (Path(julia.__file__).parents[1] / "juliapkg.json").read_text()
"""What tvbo's own ``juliapkg.json`` declares."""


@pytest.fixture
def read_only(tmp_path):
    """``(project, depot)``: the project, holding juliapkg's record of a resolution, and an empty depot, both read-only for the test and writable again after it."""
    project, depot = tmp_path / "project", tmp_path / "depot"
    (project / "pyjuliapkg").mkdir(parents=True)
    depot.mkdir()
    yield project, depot
    for path in (project / "pyjuliapkg", project, depot):
        path.chmod(0o755)


def _seal(*paths):
    """*paths* read-only, skipping where file permissions do not bind this user, as for root."""
    for path in paths:
        path.chmod(0o555)
    if os.access(paths[0], os.W_OK):
        pytest.skip("file permissions do not bind this user")


@pytest.fixture
def environment(monkeypatch, tmp_path):
    """A copy of the process environment, holding no juliacall setting and no ``TVBO_CACHE``, the image's depot and a cache directory of the test's own, and no ``-X`` option, each restored after the test."""
    variables = {k: v for k, v in os.environ.items() if k not in (*JULIACALL, "TVBO_CACHE")}
    monkeypatch.setattr(
        os, "environ", variables | {"JULIA_DEPOT_PATH": "/image/depot", "XDG_CACHE_HOME": str(tmp_path / "cache")}
    )
    monkeypatch.setattr(sys, "_xoptions", {})
    return monkeypatch


@pytest.fixture
def fake_juliacall(tmp_path, monkeypatch):
    """A juliacall that starts no Julia (:data:`FAKE_JULIACALL`), importable and not yet imported, and no Julia started in this process."""
    (tmp_path / "fake").mkdir()
    (tmp_path / "fake" / "juliacall.py").write_text(FAKE_JULIACALL)
    monkeypatch.setitem(sys.modules, "juliacall", None)
    monkeypatch.delitem(sys.modules, "juliacall")
    monkeypatch.syspath_prepend(tmp_path / "fake")
    monkeypatch.setattr(julia, "_julia_main", None)


def _resolved(project, monkeypatch, stale=False):
    """*project* as juliapkg's project, holding juliapkg's record of a resolution by a stand-in Julia of the packages the ``juliapkg.json`` files found now declare or, *stale*, of all but one of them; the stand-in's path."""
    exe = project.parent / "julia"
    exe.write_text("#!/bin/sh\necho julia version 1.11.0\n")
    exe.chmod(0o755)
    files = {name: {"timestamp": os.path.getmtime(name), "hash_sha256": deps._get_hash(name)} for name in deps.deps_files()}
    packages = [package.dict() for package in deps.find_requirements()[1]]
    meta = {
        "meta_version": deps.META_VERSION,
        "dev": STATE["dev"],
        "version": "1.11.0",
        "executable": str(exe),
        "libjulia": "/image/lib/libjulia.so",
        "bindir": "/image/bin",
        "deps_files": files,
        "pkgs": packages[1:] if stale else packages,
        "offline": bool(STATE["offline"]),
        "override_executable": STATE["override_executable"],
    }
    (project / "pyjuliapkg" / "meta.json").write_text(json.dumps(meta))
    monkeypatch.setitem(STATE, "project", str(project))
    monkeypatch.setitem(STATE, "meta", str(project / "pyjuliapkg" / "meta.json"))
    return str(exe)


def test_a_read_only_install_starts_juliacall_from_its_record_with_the_users_cache_depot(read_only, environment):
    project, depot = read_only
    exe = _resolved(project, environment)
    environment.setitem(STATE, "depot", str(depot))
    _seal(project / "pyjuliapkg", project, depot)
    start = julia._read_only_environment()
    assert [start[name] for name in JULIACALL] == [exe, str(project), "/image/lib/libjulia.so", "/image/bin"]
    cache = Path(os.environ["XDG_CACHE_HOME"], "tvbo", "julia-depot")
    assert start["JULIA_DEPOT_PATH"].split(os.pathsep) == [str(cache), "/image/depot"] and cache.is_dir()


def test_the_cache_depot_is_under_the_home_directory_where_xdg_cache_home_is_unset(environment, tmp_path):
    environment.delitem(os.environ, "XDG_CACHE_HOME")
    environment.setitem(os.environ, "HOME", str(tmp_path))
    assert julia._cache_depot() == str(tmp_path / ".cache" / "tvbo" / "julia-depot")


def test_tvbo_s_cache_setting_moves_the_cache_depot(environment, tmp_path):
    """As it moves the git code sources tvbo fetches."""
    environment.setitem(os.environ, "TVBO_CACHE", str(tmp_path / "kit" / ".cache" / "tvbo"))
    assert julia._cache_depot() == str(tmp_path / "kit" / ".cache" / "tvbo" / "julia-depot")


def test_a_start_once_set_asks_for_nothing_more(read_only, environment):
    """As when a first start failed after setting it, or a child process inherits it."""
    project, depot = read_only
    _resolved(project, environment)
    environment.setitem(STATE, "depot", str(depot))
    _seal(project / "pyjuliapkg", project, depot)
    os.environ.update(julia._read_only_environment())
    assert julia._read_only_environment() == {}


def test_an_install_whose_project_can_be_written_is_left_to_juliapkg(read_only, environment):
    project, depot = read_only
    _resolved(project, environment)
    environment.setitem(STATE, "depot", str(depot))
    _seal(depot)
    assert julia._read_only_environment() == {}


def test_a_project_not_made_yet_where_it_can_be_made_is_left_to_juliapkg(read_only, environment):
    """As a fresh environment's is before juliapkg first resolves it."""
    project, _ = read_only
    environment.setitem(STATE, "project", str(project / "julia_env"))
    assert julia._read_only_environment() == {}


@pytest.mark.parametrize("parent_writable", [True, False])
def test_a_depot_not_made_yet_is_judged_by_its_nearest_existing_ancestor(read_only, environment, parent_writable):
    project, depot = read_only
    _resolved(project, environment)
    environment.setitem(STATE, "depot", str(depot / "julia"))
    _seal(project / "pyjuliapkg", project, *([] if parent_writable else [depot]))
    assert ("JULIA_DEPOT_PATH" in julia._read_only_environment()) is not parent_writable


def _declare(where, content, monkeypatch):
    """*where* on ``sys.path``, holding a ``tvbo/juliapkg.json`` with *content*, as an image's stub tvbo or a kit's overlay of it does."""
    (where / "tvbo").mkdir(parents=True)
    (where / "tvbo" / "juliapkg.json").write_text(content)
    monkeypatch.syspath_prepend(where)


@pytest.mark.parametrize("same", [True, False])
def test_a_record_is_current_by_what_the_files_found_declare_wherever_they_lie(read_only, environment, tmp_path, same):
    """Recorded with the files at one path and started with them at another, as juliapkg itself refuses to."""
    project, _ = read_only
    _declare(tmp_path / "stub", TVBO_DECLARES, environment)
    exe = _resolved(project, environment)
    sys.path.remove(str(tmp_path / "stub"))
    declared = json.loads(TVBO_DECLARES)
    declared["packages"] |= {} if same else {"Example": {"uuid": "7876af07-990d-54b4-ab0e-23690620f79a"}}
    _declare(tmp_path / "overlay", json.dumps(declared), environment)
    _seal(project / "pyjuliapkg", project)
    assert not deps.can_skip_resolve()
    if same:
        assert julia._read_only_environment()["PYTHON_JULIACALL_EXE"] == exe
    else:
        with pytest.raises(
            RuntimeError,
            match=f"{project} was resolved for another Julia or other packages than the juliapkg.json files found here declare",
        ):
            julia._read_only_environment()


def test_a_read_only_install_whose_record_is_for_other_packages_is_refused(read_only, environment):
    project, _ = read_only
    _resolved(project, environment, stale=True)
    _seal(project / "pyjuliapkg", project)
    with pytest.raises(RuntimeError, match=f"{project} was resolved for another Julia or other packages"):
        julia._read_only_environment()


@pytest.mark.parametrize("record", [None, {"meta_version": deps.META_VERSION - 1}])
def test_a_read_only_install_without_a_record_this_juliapkg_reads_is_refused_as_such(read_only, environment, record):
    """Never resolved, or resolved by another version of juliapkg."""
    project, _ = read_only
    environment.setitem(STATE, "project", str(project))
    environment.setitem(STATE, "meta", str(project / "pyjuliapkg" / "meta.json"))
    if record:
        (project / "pyjuliapkg" / "meta.json").write_text(json.dumps(record))
    _seal(project / "pyjuliapkg", project)
    with pytest.raises(RuntimeError, match=f"{project} holds no record of a resolution this juliapkg reads"):
        julia._read_only_environment()


@pytest.mark.parametrize(
    ("variables", "xoptions"), [({"PYTHON_JULIACALL_BINDIR": "/own/bin"}, {}), ({}, {"juliacall-home": "/own/bin"})]
)
def test_a_juliacall_setting_of_the_users_leaves_all_four_to_it(read_only, environment, variables, xoptions):
    project, depot = read_only
    _resolved(project, environment)
    environment.setitem(STATE, "depot", str(depot))
    _seal(project / "pyjuliapkg", project)
    os.environ.update(variables)
    environment.setattr(sys, "_xoptions", xoptions)
    assert julia._read_only_environment() == {}


@pytest.mark.parametrize("start", ["tvbo's", "inherited", "own"])
def test_a_package_is_added_only_to_a_project_julia_runs_in_that_can_be_written(
    read_only, environment, fake_juliacall, tmp_path, start
):
    """Julia runs in the read-only install's project where tvbo started it from there and where a child process inherits that start, and in the user's own project where they start it themselves."""
    project, _ = read_only
    exe = _resolved(project, environment)
    _seal(project / "pyjuliapkg", project)
    runs_in = {"tvbo's": None, "inherited": project, "own": tmp_path / "own"}[start]
    if runs_in:
        os.environ.update(PYTHON_JULIACALL_PROJECT=str(runs_in), PYTHON_JULIACALL_EXE=exe)
    Main = julia.get_julia()[1]
    environment.setattr(Main, "evaluated", [])
    with pytest.raises(RuntimeError) as raised:
        julia.eval_with_auto_install("using Foo")
    added = start == "own"
    assert Main.evaluated[:2] == ["using Foo", 'import Pkg; Pkg.add("Foo")'][: 1 + added]
    assert (
        f"Julia package Foo is not in the Julia project {project / 'Project.toml'}, which cannot be written"
        in "".join(getattr(raised.value, "__notes__", []))
    ) is not added


def test_julia_without_juliacall_names_the_extra_to_install(environment, monkeypatch):
    monkeypatch.delitem(sys.modules, "juliacall", raising=False)
    monkeypatch.setattr(julia, "_julia_main", None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, package=None: None)
    with pytest.raises(ImportError, match=r"tvbo\[julia\]"):
        julia.get_julia()


def test_juliapkg_missing_is_not_reported_as_juliacall_missing(environment, fake_juliacall):
    environment.setitem(sys.modules, "juliapkg.state", None)
    with pytest.raises(ImportError, match="juliapkg"):
        julia.get_julia()


def test_julia_started_elsewhere_is_taken_as_it_is(read_only, environment, monkeypatch):
    """Even beside a record a start of its own would refuse."""
    project, _ = read_only
    _resolved(project, environment, stale=True)
    _seal(project / "pyjuliapkg", project)
    started = types.ModuleType("juliacall")
    started.Main = object()
    monkeypatch.setitem(sys.modules, "juliacall", started)
    monkeypatch.setattr(julia, "_julia_main", None)
    assert julia.get_julia()[1] is started.Main


def test_two_threads_start_julia_once(environment, fake_juliacall):
    prepared = []

    def slow_environment():
        prepared.append(threading.get_ident())
        time.sleep(0.2)
        return {}

    environment.setattr(julia, "_read_only_environment", slow_environment)
    started = []
    threads = [threading.Thread(target=lambda: started.append(julia.get_julia()[1])) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(prepared) == 1 and started[0] is started[1]


@pytest.mark.julia
@pytest.mark.backend_julia
@pytest.mark.xdist_group("julia")
def test_julia_starts_from_a_read_only_install(read_only, tmp_path):
    """Julia starts in a process of its own, since juliacall starts it once per process, and from a copy of this environment's project as juliapkg last resolved it, so this environment's own project is neither locked nor resolved; it compiles into a cache depot that outlives the process, which Julia's own children and a child process start with too."""
    if importlib.util.find_spec("juliacall") is None:
        pytest.skip("needs juliacall")
    try:
        julia._current_record()
    except RuntimeError:
        pytest.skip("needs this environment's Julia project resolved for the packages declared now")
    project, depot = read_only
    for name in ("Project.toml", "Manifest.toml"):
        shutil.copy(Path(STATE["project"]) / name, project / name)
    shutil.copy(STATE["meta"], project / "pyjuliapkg" / "meta.json")
    _seal(project / "pyjuliapkg", project, depot)
    held = sorted(project.rglob("*"))
    depots = os.pathsep.join([str(depot), os.environ.get("JULIA_DEPOT_PATH", STATE["depot"] + os.pathsep)])
    env = {
        **os.environ,
        "PYTHON_JULIAPKG_PROJECT": str(project),
        "JULIA_DEPOT_PATH": depots,
        "TVBO_CACHE": str(tmp_path / "cache"),
    }
    run = subprocess.run([sys.executable, "-c", START], env=env, capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-3000:]
    two, first, julia_depots, child = run.stdout.splitlines()[-4:]
    cache = tmp_path / "cache" / "julia-depot"
    assert two == "2"
    assert first == str(cache) and cache.is_dir()
    assert julia_depots == os.pathsep.join([str(cache), depots])
    assert child == "{}"
    assert sorted(project.rglob("*")) == held
    assert not any(depot.iterdir())


KIT_CACHE = {
    "slurm": ("run.sbatch", 'export TVBO_CACHE="$(pwd)/.cache/tvbo"'),
    "snakemake": ("Snakefile", '"export TVBO_CACHE=$PWD/.cache/tvbo && "'),
    "nextflow": ("nextflow.config", 'env.TVBO_CACHE = "${projectDir}/.cache/tvbo"'),
}
"""Each engine's kit file and the line in it that points tvbo's cache into the kit where it runs in a container."""


@pytest.mark.parametrize("engine", ENGINES)
def test_a_container_kit_keeps_the_cache_depot_in_the_kit(tmp_path, engine):
    """On the cluster's scratch, rather than under a home directory with a small quota."""
    written, line = KIT_CACHE[engine]
    assert line in (_kit(tmp_path, engine, _experiment(tmp_path, "cpu")) / written).read_text()
