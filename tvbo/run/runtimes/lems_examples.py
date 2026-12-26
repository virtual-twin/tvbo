"""The examples NeuroML ships with, run by jNeuroML itself, as the reference tvbo's own documents are compared with."""

from __future__ import annotations

import contextlib
import functools
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from tvbo.specify.units import unit_multiplier

_NML2_REPO = "https://github.com/NeuroML/NeuroML2.git"


_NML2_BRANCH = "master"


@functools.cache
def lems_examples_dir() -> Path:
    """The ``LEMSexamples`` folder of the NeuroML2 repository: the one ``NEUROML2_DIR`` names, else a clone kept in tvbo's cache (``TVBO_CACHE_DIR``, by default ``~/.cache/tvbo``), made at the first call."""
    stated = os.environ.get("NEUROML2_DIR")
    cache = Path(os.environ.get("TVBO_CACHE_DIR", Path.home() / ".cache" / "tvbo"))
    root = Path(stated) if stated else cache / "NeuroML2"
    examples = root / "LEMSexamples"
    if examples.is_dir():
        return examples
    if stated:
        raise FileNotFoundError(f"NEUROML2_DIR={stated} does not contain LEMSexamples/")
    print(f"Cloning NeuroML2 reference repo to {root} ...")
    cache.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "-b", _NML2_BRANCH, _NML2_REPO, str(root)],
        check=True,
        capture_output=True,
        text=True,
    )
    return examples


def read_neuroml_example(name: str) -> str:
    """The text of the NeuroML example *name*, such as ``NML2_FullCell.nml``, in the same repository."""
    return (lems_examples_dir().parent / "examples" / name).read_text(encoding="utf-8")


@contextlib.contextmanager
def _lems_directory_lock(cwd: Path):
    """Serialise runs sharing a LEMS example directory.

    A run clears ``results/`` before invoking jNeuroML and collects from it afterwards, so two runs in the same directory delete each other's outputs.
    The whole clear-run-collect sequence therefore holds an advisory lock. Where ``fcntl`` is unavailable the lock is skipped, and concurrent callers must pass distinct ``cwd`` themselves.
    """
    try:
        import fcntl
    except ImportError:
        yield
        return

    cwd.mkdir(parents=True, exist_ok=True)
    with open(cwd / ".tvbo-lems.lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def run_lems_example(lems_file: str, cwd: str | Path | None = None) -> dict[str, np.ndarray]:
    """Run a LEMS XML file via jNeuroML and return {filename: array} for each .dat output.

    Parameters
    ----------
    lems_file : str
        Name of the LEMS file (e.g., 'LEMS_NML2_Ex9_FN.xml'). cwd : path, optional Working directory.  Defaults to the LEMSexamples directory.

    Returns:
    -------
    dict mapping output filename to (n_time, n_cols) numpy arrays.
    """
    cwd = Path(cwd) if cwd is not None else lems_examples_dir()
    with _lems_directory_lock(cwd):
        return _run_lems_example(lems_file, cwd)


def _run_lems_example(lems_file: str, cwd: Path) -> dict[str, np.ndarray]:
    """Run one LEMS file in *cwd*, which the caller has locked for exclusive use."""
    import pyneuroml
    from pyneuroml import JNEUROML_VERSION

    jar_dir = Path(pyneuroml.__file__).parent / "lib"
    jar = jar_dir / f"jNeuroML-{JNEUROML_VERSION}-jar-with-dependencies.jar"

    # Ensure results directory exists and clear stale outputs from prior runs.
    results_dir = cwd / "results"
    results_dir.mkdir(exist_ok=True)
    output_globs = ("*.dat", "*.v.dat", "*.h5", "*.csv")
    for pat in output_globs:
        for f in results_dir.glob(pat):
            f.unlink()

    start_time = time.time()

    def _discover_neuron_home() -> str | None:
        """Resolve a usable NEURON home directory for jNeuroML NEURON mode."""
        env_home = os.environ.get("NEURON_HOME") or os.environ.get("NRNHOME")
        if env_home:
            return env_home

        try:
            import neuron  # type: ignore

            root = Path(neuron.__file__).resolve().parent / ".data"
            if (root / "bin" / "nrniv").exists():
                return str(root)
        except Exception:
            pass

        # Fall back to sys.prefix (venv root) when nrniv lives there
        candidate = Path(sys.prefix) / "bin" / "nrniv"
        if candidate.exists():
            return str(Path(sys.prefix))

        return None

    def _build_neuron_env() -> dict[str, str]:
        env = dict(os.environ)
        neuron_home = _discover_neuron_home()
        if neuron_home:
            env.setdefault("NEURON_HOME", neuron_home)
            env.setdefault("NRNHOME", neuron_home)
        # Ensure venv bin/ is on PATH so jnml and nrniv are discoverable
        venv_bin = str(Path(sys.prefix) / "bin")
        cur_path = env.get("PATH", "")
        if venv_bin not in cur_path.split(os.pathsep):
            env["PATH"] = venv_bin + os.pathsep + cur_path
        return env

    def _run(lems_name: str) -> subprocess.CompletedProcess:
        """Run one LEMS file through the jNeuroML jar.

        `-nogui` suppresses the plot window but not AWT itself: on macOS the JVM still opens a WindowServer connection and blocks there forever, so a 1-second simulation hits the timeout instead. pyNeuroML adds the headless property for exactly this reason whenever it passes `-nogui`, and this path builds its own command line rather than going through it.
        """
        headless = [] if os.name == "nt" else ["-Djava.awt.headless=true"]
        return subprocess.run(
            ["java", *headless, "-jar", str(jar), str(lems_name), "-nogui"],
            capture_output=True,
            text=True,
            cwd=str(cwd),
            timeout=600,
        )

    def _run_neuron_backend(lems_name: str) -> subprocess.CompletedProcess:
        """Generate and execute a LEMS model through NEURON backend."""
        env = _build_neuron_env()

        jnml = shutil.which("jnml") or shutil.which("jnml", path=str(Path(sys.prefix) / "bin"))
        if not jnml:
            return subprocess.CompletedProcess(
                args=["jnml", lems_name, "-neuron", "-nogui"],
                returncode=127,
                stdout="",
                stderr="jnml command not found in PATH",
            )

        generated = subprocess.run(
            [jnml, str(lems_name), "-neuron", "-nogui"],
            capture_output=True,
            text=True,
            cwd=str(cwd),
            timeout=600,
            env=env,
        )
        if generated.returncode != 0:
            return generated

        nrnivmodl = None
        nrnhome = env.get("NRNHOME") or env.get("NEURON_HOME")
        if nrnhome:
            candidate = Path(nrnhome) / "bin" / "nrnivmodl"
            if candidate.exists():
                nrnivmodl = str(candidate)
        if nrnivmodl is None:
            nrnivmodl = shutil.which("nrnivmodl")

        compile_stdout = ""
        compile_stderr = ""
        if nrnivmodl:
            compiled = subprocess.run(
                [nrnivmodl],
                capture_output=True,
                text=True,
                cwd=str(cwd),
                timeout=600,
                env=env,
            )
            compile_stdout = compiled.stdout
            compile_stderr = compiled.stderr
            if compiled.returncode != 0:
                return subprocess.CompletedProcess(
                    args=compiled.args,
                    returncode=compiled.returncode,
                    stdout="\n".join([generated.stdout, compile_stdout]).strip(),
                    stderr="\n".join([generated.stderr, compile_stderr]).strip(),
                )

        nrn_script = cwd / f"{Path(lems_name).stem}_nrn.py"
        if not nrn_script.exists():
            return subprocess.CompletedProcess(
                args=[sys.executable, nrn_script.name],
                returncode=1,
                stdout="\n".join([generated.stdout, compile_stdout]).strip(),
                stderr="\n".join(
                    [generated.stderr, compile_stderr, f"Generated NEURON script not found: {nrn_script.name}"]
                ).strip(),
            )

        ran = subprocess.run(
            [sys.executable, nrn_script.name],
            capture_output=True,
            text=True,
            cwd=str(cwd),
            timeout=600,
            env=env,
        )
        return subprocess.CompletedProcess(
            args=ran.args,
            returncode=ran.returncode,
            stdout="\n".join([generated.stdout, compile_stdout, ran.stdout]).strip(),
            stderr="\n".join([generated.stderr, compile_stderr, ran.stderr]).strip(),
        )

    def _collect_outputs() -> dict[str, np.ndarray]:
        outputs = {}
        candidates = []
        for pat in output_globs:
            candidates.extend(results_dir.glob(pat))
            candidates.extend(cwd.glob(pat))

        fresh = [p for p in candidates if p.stat().st_mtime >= (start_time - 0.5)]
        if not fresh:
            for pat in output_globs:
                fresh.extend(results_dir.glob(pat))

        for out_file in sorted(fresh):
            # Skip binary outputs for now; this helper is trace-oriented.
            if out_file.suffix.lower() in {".h5"}:
                continue
            try:
                arr = np.loadtxt(str(out_file))
            except Exception:
                continue
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            outputs[out_file.name] = arr

        return outputs

    def _inject_probe_output(src: Path, dst: Path) -> bool:
        """Create a temporary LEMS file with OutputFile from Display lines."""
        tree = ElementTree.parse(src)
        root = tree.getroot()

        sim = root.find("Simulation")
        if sim is None:
            return False

        if sim.find("OutputFile") is not None or sim.find("EventOutputFile") is not None:
            return False

        quantities = []
        for disp in sim.findall("Display"):
            for line in disp.findall("Line"):
                q = line.attrib.get("quantity")
                if q and q not in quantities:
                    quantities.append(q)

        if not quantities:
            return False

        of = ElementTree.SubElement(sim, "OutputFile", id="of_auto", fileName="results/auto.dat")
        for i, q in enumerate(quantities):
            ElementTree.SubElement(of, "OutputColumn", id=f"c{i}", quantity=q)

        tree.write(dst, encoding="unicode")
        return True

    result = _run(lems_file)
    if result.returncode != 0:
        text = "\n".join([result.stdout or "", result.stderr or ""])
        needs_neuron = "MULTICOMPARTMENTAL_CELL_MODEL" in text or "requires Neuron" in text or "Ex25" in lems_file

        if needs_neuron:
            result = _run_neuron_backend(lems_file)

        if result.returncode != 0:
            merged = "\n".join([result.stdout or "", result.stderr or ""])
            raise RuntimeError(f"jNeuroML failed (rc={result.returncode}):\n{merged[-4000:]}")

    outputs = _collect_outputs()

    if not outputs:  # a Display-only example needs an injected OutputFile before traces exist
        src = cwd / lems_file
        probe_name = f"__tvbo_probe__{Path(lems_file).name}"
        probe_path = cwd / probe_name
        try:
            if _inject_probe_output(src, probe_path):
                result = _run(probe_name)
                if result.returncode != 0:
                    raise RuntimeError(f"jNeuroML probe run failed (rc={result.returncode}):\n{result.stderr[-2000:]}")
                outputs = _collect_outputs()
        finally:
            if probe_path.exists():
                probe_path.unlink()

    if not outputs:
        raise RuntimeError(f"jNeuroML produced no output .dat files for {lems_file}")

    return outputs


def parse_lems_output_columns(lems_file: str) -> dict[str, list[str]]:
    """Parse OutputFile → OutputColumn quantities from a LEMS file.

    Returns:
    -------
    dict mapping output filename (e.g. 'ex14.dat') to list of quantity strings.
    """
    path = lems_examples_dir() / lems_file
    tree = ElementTree.parse(path)
    root = tree.getroot()
    sim = root.find("Simulation")
    if sim is None:
        return {}

    result = {}
    for of in sim.findall("OutputFile"):
        fname = of.attrib.get("fileName", "")
        # Strip path prefixes
        if fname.startswith("./"):
            fname = fname[2:]
        if fname.startswith("results/"):
            fname = fname[len("results/") :]
        quantities = [oc.attrib.get("quantity", "") for oc in of.findall("OutputColumn")]
        result[fname] = quantities
    return result


def si_quantities(result) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The time and each course of *result*, the run of ``exp.run("neuroml")``, in SI units and under its ``<node>/<variable>`` quantity, as a LEMS simulator writes its own output."""
    data, units = result.integration.data, result.integration.units
    courses = {}
    for variable in map(str, data.coords["variable"].values):
        for node in data.coords["node"].values:
            course = data.sel(variable=variable, node=node)
            if course.notnull().any():
                courses[f"{node}/{variable}"] = course.values * float(unit_multiplier(units.get(variable, "dimensionless")))
    return data.time.values * float(unit_multiplier(result.source._clock())), courses
