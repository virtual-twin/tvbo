"""Runs a LEMS document through pyNeuroML, on the simulator asked for, and reads what its output files hold.

The document says itself what it records: each ``OutputColumn`` of an ``OutputFile`` names the population, the instance and the variable of one column. LEMS counts time in seconds from the start of the run and writes every quantity in SI units; the recording is on the clock of the experiment and in the unit each variable declares.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from typing import Any

import numpy as np

from tvbo.specify.units import unit_multiplier

SIMULATORS = {
    "jneuroml": "run_lems_with_jneuroml",
    "neuron": "run_lems_with_jneuroml_neuron",
    "brian2": "run_lems_with_jneuroml_brian2",
    "netpyne": "run_lems_with_jneuroml_netpyne",
    "eden": "run_lems_with_eden",
}
"""Simulator → the pyNeuroML function that runs a LEMS document on it. ``jneuroml`` is the reference LEMS engine; the next three run code jNeuroML exports."""


def run(code: str, experiment, results_root=None, initial_conditions=None, backend: str = "jneuroml") -> dict[str, Any]:
    """What the document *code* records of *experiment* on the simulator *backend* (`SIMULATORS`).

    Raises:
        ValueError: *backend* names no simulator.
        RuntimeError: The simulator fails or writes no output.
    """
    if backend.lower() not in SIMULATORS:
        raise ValueError(f"Unknown NeuroML backend {backend!r}. Supported: {', '.join(sorted(SIMULATORS))}")
    document = ElementTree.fromstring(code)
    with tempfile.TemporaryDirectory() as directory:
        document_file = Path(directory, "tvbo_lems_sim.xml")
        document_file.write_text(code)
        Path(directory, "results").mkdir()
        _simulate(backend.lower(), document_file)
        time, columns = _columns(document, Path(directory))
    return _recording(document, time, columns, experiment)


def _columns(document, directory: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The time column and each recorded quantity of the output files *document* names, found under *directory* or in it, since Brian2 and EDEN write to the working directory whatever path the document gives."""
    columns = {}
    for output in _elements(document, "OutputFile"):
        name = Path(output.get("fileName"))
        written = next((path for path in (directory / name, directory / name.name) if path.exists()), None)
        if written is None:
            raise RuntimeError(f"the simulator wrote no {name}, which the LEMS document asks for")
        table = np.loadtxt(written, ndmin=2)
        time = table[:, 0]
        columns |= {column.get("quantity"): table[:, k] for k, column in enumerate(_elements(output, "OutputColumn"), 1)}
    return time, columns


def _elements(element, tag: str) -> list:
    """The elements below *element* named *tag*, in any namespace."""
    return [child for child in element.iter() if child.tag.rsplit("}", 1)[-1] == tag]


def _recording(document, time, columns, experiment) -> dict[str, Any]:
    """*columns* over (time, variable, node), NaN where an instance has no such variable. A quantity reads ``<population>[<instance>]/<variable>`` or a longer path, whose last part is the variable and whose rest is the node, named only where the document records several."""
    from tvbo.specify.elaboration.nodes import dynamics_library

    places = {quantity: quantity.rpartition("/")[::2] for quantity in columns}
    nodes = list(dict.fromkeys(node for node, _ in places.values()))
    variables = list(dict.fromkeys(variable for _, variable in places.values()))
    data = np.full((len(time), len(variables), len(nodes)), np.nan)
    dimensions = {exposure.get("name"): exposure.get("dimension") for exposure in _elements(document, "Exposure")}
    units = {
        str(name): getattr(variable, "unit", None)
        for model in [experiment.dynamics, *dynamics_library(experiment).values()]
        if model is not None
        for name, variable in model.state_variables.items()
    }
    for quantity, (node, variable) in places.items():
        dimensional = units.get(variable) is not None and dimensions.get(variable) != "none"
        in_si = float(unit_multiplier(str(units[variable]))) if dimensional else 1.0
        data[:, variables.index(variable), nodes.index(node)] = columns[quantity] / in_si
    seconds = float(unit_multiplier(experiment._clock()))
    recording = {
        "time": time / seconds,
        "data": data,
        "variables": variables,
        "opening": 0.0,
    }
    return recording | ({"nodes": nodes} if len(nodes) > 1 else {})


def _simulate(backend: str, document: Path) -> None:
    """Run the LEMS file *document* on *backend*, in its directory."""
    from pyneuroml import pynml

    with _environment(backend):
        if backend == "brian2":
            done = _run_brian2(pynml, document)
        elif backend == "netpyne":
            done = _run_netpyne(pynml, document)
        elif backend == "eden":
            with contextlib.chdir(document.parent):
                done = pynml.run_lems_with_eden(document.name, load_saved_data=False, verbose=False)
        else:
            done = getattr(pynml, SIMULATORS[backend])(
                document.name,
                nogui=True,
                load_saved_data=False,
                exec_in_dir=str(document.parent),
                verbose=False,
                exit_on_fail=False,
            )
    if not done:
        raise RuntimeError(f"pyNeuroML runner {SIMULATORS[backend]}() failed (backend={backend!r})")


@contextlib.contextmanager
def _environment(backend: str):
    """The process as pyNeuroML's runners need it, put back when they return: ``NEURON_HOME`` and NEURON's folder on ``PATH`` for the exports compiled with ``nrnivmodl``, which lies beside the interpreter in a venv that is not active; the JVM as a macOS background process, which ``-Djava.awt.headless`` alone does not make it; a second ``sys.argv`` entry, which pyNeuroML's Brian2 runner reads unconditionally; and ``PYTHONPATH``, which the runners rewrite."""
    set_here = {}
    if backend in ("neuron", "netpyne") and "NEURON_HOME" not in os.environ:
        beside = Path(sys.prefix, "bin", "nrniv")
        nrniv = shutil.which("nrniv") or (str(beside) if beside.exists() else None)
        if nrniv:
            folder = Path(nrniv).parent
            set_here["NEURON_HOME"] = str(folder.parent)
            set_here["PATH"] = os.pathsep.join([str(folder), os.environ.get("PATH", "")])
    background = "-Dapple.awt.UIElement=true"
    if sys.platform == "darwin" and background not in os.environ.get("JDK_JAVA_OPTIONS", ""):
        set_here["JDK_JAVA_OPTIONS"] = f"{os.environ.get('JDK_JAVA_OPTIONS', '')} {background}".strip()
    before = {name: os.environ.get(name) for name in (*set_here, "PYTHONPATH")}
    argv, path = sys.argv[:], sys.path[:]
    os.environ.update(set_here)
    sys.argv = [*argv, ""] if len(argv) < 2 else argv[:]
    try:
        yield
    finally:
        sys.argv, sys.path[:] = argv, path
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _run_netpyne(pynml, document: Path) -> bool:
    """Run *document* on NetPyNE, whose jNeuroML export cannot hold a cell that is a LEMS ``ComponentType`` of its own.

    The export looks the cell up in the ``.net.nml`` through ``importNeuroML2SimulateAnalyze``, where libNeuroML finds none and the run crashes. So the scripts are generated and compiled without being run, and the Python is changed to build the network's parameters directly from the one population the ``.net.nml`` names, and to record from the point process that is the cell.
    """
    folder = document.parent
    generated = pynml.run_lems_with_jneuroml_netpyne(
        document.name, only_generate_scripts=True, exec_in_dir=str(folder), verbose=False, exit_on_fail=False
    )
    script, network = folder / f"{document.stem}_netpyne.py", folder / f"{document.stem}.net.nml"
    if not generated or not script.exists() or not network.exists():
        return False
    if compiler := shutil.which("nrnivmodl"):
        subprocess.run([compiler], cwd=folder, capture_output=True, check=False)
    population = re.search(r'<population\s+id="([^"]+)"\s+component="([^"]+)"\s+size="([^"]+)"', network.read_text())
    if not population:
        return False
    pop_name, component, pop_size = population.groups()
    direct_build = (
        f"_import_os = __import__('os'); _import_glob = __import__('glob')\n"
        f"        from netpyne import specs as _np_specs\n"
        f"        for _d in _import_glob.glob(_import_os.path.join(_import_os.getcwd(), '*')):\n"
        f"            if not _import_os.path.isdir(_d): continue\n"
        f"            for _lib in ('libnrnmech.dylib', 'libnrnmech.so'):\n"
        f"                _p = _import_os.path.join(_d, _lib)\n"
        f"                if _import_os.path.isfile(_p):\n"
        f"                    if not hasattr(h, '{component}'):\n"
        f"                        h.nrn_load_dll(_p)\n"
        f"                    break\n"
        f"        _netParams = _np_specs.NetParams()\n"
        f"        _netParams.cellParams['{component}'] = {{\n"
        f"            'secs': {{'soma': {{\n"
        f"                'geom': {{'diam': 18.8, 'L': 18.8, 'Ra': 123.0}},\n"
        f"                'pointps': {{'{component}': {{'mod': '{component}', 'loc': 0.5}}}},\n"
        f"            }}}}\n"
        f"        }}\n"
        f"        _netParams.popParams['{pop_name}'] = {{'cellType': '{component}', 'numCells': {pop_size}}}\n"
        f"        from netpyne.sim import run as _np_run_mod\n"
        f"        _orig_preRun = _np_run_mod.preRun\n"
        f"        def _safe_preRun(_opr=_orig_preRun):\n"
        f"            _opr()\n"
        f"            sim.pc.set_maxstep(h.dt + 1)  # ensure mindelay > dt for psolve\n"
        f"        _np_run_mod.preRun = _safe_preRun\n"
        f"        try:\n"
        f"            sim.createSimulateAnalyze(netParams=_netParams, simConfig=self.simConfig)\n"
        f"        finally:\n"
        f"            _np_run_mod.preRun = _orig_preRun\n"
        f"        self.gids = {{'{pop_name}': [c.gid for c in sim.net.cells if c.tags.get('pop') == '{pop_name}']}}"
    )
    code = re.sub(r"('conds':)", f"'pointp': '{component}', \\1", script.read_text())
    code = re.sub(
        r",\s*'cellLabel'\s*:\s*\d+", "", code
    )  # NetPyNE tags no cell built this way with one, so the condition never holds
    code = re.sub(r"self\.gids\s*=\s*sim\.importNeuroML2SimulateAnalyze\([^)]+\)", direct_build, code)
    simulation = _execute(code, script)["NetPyNESimulation"]
    with contextlib.chdir(folder):
        simulation().run()
    return True


def _run_brian2(pynml, document: Path) -> bool:
    """Run *document* on Brian2, whose jNeuroML export (v0.14.0) has two defects patched here: an empty ``if show_gui:`` block, an ``IndentationError``, and monitored variables prefixed with the component id, ``'fhn_V'`` where the equations say ``V``."""
    generated = pynml.run_jneuroml(
        "", document.name, "-brian2", exec_in_dir=str(document.parent), verbose=False, exit_on_fail=False
    )
    script = document.with_name(f"{document.stem}_brian2.py")
    if not generated or not script.exists():
        return False
    code = re.sub(r"(if\s+[^:]+:\s*)\n\n(?=\S|#)", r"\1\n    pass\n\n", script.read_text())
    code = re.sub(r"'(\w+?)_(\w+)'(\s*,\s*record=)", r"'\2'\3", code)
    code = re.sub(r"\.(\w+?)_(\w+)\[", r".\2[", code)
    sys.argv[1] = "-nogui"
    _execute(code, script)
    return True


def _execute(code: str, script: Path) -> dict[str, Any]:
    """The names the generated *code* defines, executed in the folder of *script*, which it imports from."""
    namespace: dict[str, Any] = {}
    sys.path.insert(0, str(script.parent))
    with contextlib.chdir(script.parent):
        exec(compile(code, str(script), "exec"), namespace)
    return namespace
