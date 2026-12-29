"""Python ↔ Julia bridge using juliacall (PythonCall.jl).

Replaces the legacy pyjulia (``julia`` package) which is unmaintained and emits spurious MainInclude warnings on Julia ≥ 1.3.

Julia package management is handled automatically by juliapkg via ``tvbo/juliapkg.json``. When juliacall is first imported, juliapkg will install Julia (if needed) and all declared packages. An install tvbo cannot write to, as an apptainer image is, starts from what juliapkg resolved when it was built (:func:`_read_only_environment`).
"""

import contextlib
import importlib.util
import io
import logging
import os
import re
import sys
import threading
from typing import Any

logger = logging.getLogger(__name__)

_julia_main = None
_installed_packages = set()
_start_lock = threading.Lock()
"""Held while this process starts Julia, which juliacall does once per process."""

_STARTUP = {"exe": "EXE", "project": "PROJECT", "lib": "LIB", "home": "BINDIR"}
"""juliacall's options naming the Julia it starts and the project it starts it in: each ``-X juliacall-<key>`` with its ``PYTHON_JULIACALL_<value>``."""


def _writable(path):
    """Whether *path* can be written, or made where it does not exist yet, as its nearest existing ancestor tells."""
    path = os.path.abspath(path)
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return os.access(path, os.W_OK)


def _cache_depot():
    """The user's own depot for what Julia compiles from a read-only install, ``julia-depot`` in tvbo's cache, ``$TVBO_CACHE``, else ``$XDG_CACHE_HOME/tvbo``, else ``~/.cache/tvbo``; made if it does not exist yet."""
    cache = os.environ.get("TVBO_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "tvbo"
    )
    depot = os.path.join(cache, "julia-depot")
    os.makedirs(depot, exist_ok=True)
    return depot


def _current_record():
    """The record juliapkg keeps of the resolution its project holds, where it was made by the Julia here for the packages and Julia versions the ``juliapkg.json`` files found now declare, wherever those files lie.

    juliapkg itself starts from its record only while every file it was made from lies at the path it lay at then, which a read-only install cannot promise: an image may be resolved apart from where tvbo is installed in it, and a kit puts its own tvbo on ``PYTHONPATH``. The record is compared with what the files declare instead, along with the rest of what juliapkg checks before it starts from a record.

    Raises:
        RuntimeError: If the project holds no record this juliapkg reads, or the record was made for another Julia or other packages.
        Exception: juliapkg's own, if the ``juliapkg.json`` files found declare versions of one package that no version meets.
    """
    from juliapkg.compat import Version
    from juliapkg.deps import deps_files, find_requirements, load_meta
    from juliapkg.find_julia import julia_version
    from juliapkg.state import STATE

    meta = load_meta()
    if meta is None:
        raise RuntimeError(
            f"The Julia project {STATE['project']} holds no record of a resolution this juliapkg reads: it was never resolved, or another version of juliapkg resolved it; resolve it where it can be written, as when the install is built."
        )
    with contextlib.redirect_stdout(io.StringIO()):  # juliapkg prints each file it reads
        compat, packages = find_requirements()
    if not (
        meta["override_executable"] == STATE["override_executable"]
        and meta["dev"] == STATE["dev"]
        and (STATE["offline"] or not meta["offline"])
        and str(julia_version(meta["executable"])) == meta["version"]
        and (compat is None or Version.parse(meta["version"]) in compat)
        and {p["name"]: p for p in meta["pkgs"]} == {p.name: p.dict() for p in packages}
    ):
        raise RuntimeError(
            f"The Julia project {STATE['project']} was resolved for another Julia or other packages than the juliapkg.json files found here declare ({', '.join(sorted(deps_files()))}); resolve it where it can be written, as when the install is built."
        )
    return meta


def _read_only_environment():
    """The environment variables juliacall starts Julia with, so that Julia starts from an install it cannot write to without writing into it or reaching the network: none where juliapkg's project can be written.

    juliapkg resolves the packages under a lock it writes into its project before every start, and Julia writes the caches it compiles into the first depot of ``JULIA_DEPOT_PATH``; an apptainer image is read-only whatever the permissions of its files, so both fail there. Where juliapkg's project cannot be written, juliacall is handed juliapkg's record of the resolution made when the install was built, the Julia executable, library and binary directory and the project itself, and so starts Julia without juliapkg, as ``PYTHON_JULIACALL_EXE`` and ``PYTHON_JULIACALL_PROJECT`` let it; where any of the four, or its ``-X juliacall-`` option, is set already, all four are left to that setting. An install without a record current for the Julia here and the packages declared now (:func:`_current_record`) is refused, since resolving needs a project that can be written. If the first depot cannot be written either, the user's own cache depot (:func:`_cache_depot`) is put in front of it, so compiled caches have somewhere to go, and stay for the next start, while the packages still come from the install's depot. An install whose project can be written is left to juliapkg as it is.
    """
    from juliapkg.state import STATE

    if _writable(STATE["project"]):
        return {}
    start = {}
    if not any(
        f"juliacall-{key}" in sys._xoptions or f"PYTHON_JULIACALL_{name}" in os.environ for key, name in _STARTUP.items()
    ):
        meta = _current_record()
        start = {
            "PYTHON_JULIACALL_EXE": meta["executable"],
            "PYTHON_JULIACALL_PROJECT": STATE["project"],
            "PYTHON_JULIACALL_LIB": meta["libjulia"],
            "PYTHON_JULIACALL_BINDIR": meta["bindir"],
        }
    if not _writable(STATE["depot"]):
        cache = _cache_depot()
        depots = os.environ.get("JULIA_DEPOT_PATH", STATE["depot"] + os.pathsep)  # unset, the user depot and the bundled ones
        if cache not in depots.split(os.pathsep):
            start["JULIA_DEPOT_PATH"] = os.pathsep.join([cache, depots])
    return start


def get_julia(compiled_modules=True):
    """Return the Julia Main module, started on the first call.

    On the first call juliacall and juliapkg install Julia if it is not there, resolve the packages declared in ``tvbo/juliapkg.json`` and precompile them. An install tvbo cannot write to, as an apptainer image is, starts Julia from what juliapkg resolved when it was built, with the environment :func:`_read_only_environment` gives, which stays set, so a child process starts as its parent did and Julia's own children find the depot it compiles into. That depot is ``julia-depot`` in tvbo's cache, ``~/.cache/tvbo`` by default (:func:`_cache_depot`); setting ``TVBO_CACHE`` moves it, as a kit tvbo writes does into the kit where it runs in a container, and a first depot of ``JULIA_DEPOT_PATH`` that can be written is used instead. Julia already started, by juliacall imported elsewhere, is taken as it is.

    Args:
        compiled_modules: Ignored, kept for API compatibility; juliacall always uses precompiled modules.

    Returns:
        ``(None, Main)``, for backward compatibility: the first element was pyjulia's ``Julia`` instance, which juliacall does not need.

    Raises:
        ImportError: If juliacall or juliapkg is not installed.
        RuntimeError: If an install tvbo cannot write to holds no record of a resolution current for the Julia here and the packages declared (:func:`_current_record`).
        Exception: juliapkg's own, if the ``juliapkg.json`` files found declare versions of one package that no version meets.
    """
    global _julia_main
    with _start_lock:
        if _julia_main is None:
            if "juliacall" not in sys.modules:
                if importlib.util.find_spec("juliacall") is None:
                    raise ImportError("juliacall package not installed. Run: pip install 'tvbo[julia]'")
                os.environ.update(_read_only_environment())
            from juliacall import Main

            _julia_main = Main
    return None, _julia_main


def install_julia_package(package_name: str, Main: Any | None = None, update: bool = False):
    """Install a Julia package if not already installed.

    Args:
        package_name: Name of the Julia package to install
        Main: Julia Main module (will be retrieved if None)
        update: If True, update the package to the latest version
    """
    if Main is None:
        _, Main = get_julia()

    if package_name in _installed_packages and not update:
        return

    logger.info("%s Julia package: %s...", "Updating" if update else "Installing", package_name)
    try:
        if update:
            Main.seval(f'import Pkg; Pkg.update("{package_name}")')
        else:
            Main.seval(f'import Pkg; Pkg.add("{package_name}")')
        _installed_packages.add(package_name)
        logger.info("Successfully %s %s", "updated" if update else "installed", package_name)
    except Exception as e:
        logger.warning("Failed to %s %s: %s", "update" if update else "install", package_name, e)
        raise


def eval_with_auto_install(code, max_retries=3):
    """Evaluate Julia code, automatically installing missing packages if needed, except into a Julia project that cannot be written, as an image's is, where the error names the package instead."""
    _, Main = get_julia()

    for attempt in range(max_retries):
        try:
            return Main.seval(code)
        except Exception as e:
            error_msg = str(e)
            # Check if it's a missing package error
            match = re.search(r"Package (\w+) not found", error_msg)
            if match:
                project = str(Main.seval("Base.active_project()"))
                if not _writable(os.path.dirname(project)):
                    e.add_note(
                        f"The Julia package {match.group(1)} is not in the Julia project {project}, which cannot be written, so it is not added; add it where the project can be written, as when the install is built."
                    )
                    raise
            if match and attempt < max_retries - 1:
                package_name = match.group(1)
                try:
                    install_julia_package(package_name, Main)
                    # Retry after installing
                    continue
                except Exception:
                    logger.warning("Failed to auto-install %s, re-raising original error", package_name)
                    raise e from None
            else:
                # Not a package error or max retries reached
                raise
