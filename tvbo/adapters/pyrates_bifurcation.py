"""PyRates/PyCoBi bifurcation analysis backend adapter for SimulationExperiment.

Uses PyRates to generate Fortran code for AUTO-07p, and PyCoBi as the Python interface to run parameter continuations and detect bifurcations.

Reuses the same ``Continuation`` schema as the BifurcationKit.jl backend, so ``exp.run("pyrates-bifurcation")`` and ``exp.run("bifurcationkit.jl")`` accept the same YAML specification.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import uuid
import warnings
from typing import TYPE_CHECKING

from tvbo.adapters.base import ContinuationAdapter
from tvbo.codegen.pyrates import pyrates_names

if TYPE_CHECKING:
    from tvbo.analysis.bifurcation import BifurcationResult


def _pyrates_param_name(model, name):
    """*name*, a symbol of *model*, as the Fortran PyRates compiles for AUTO-07p declares it (`pyrates_names`)."""
    return pyrates_names(model, fortran=True)[name]


class PyRatesBifurcationAdapter(ContinuationAdapter):
    """Adapter for running bifurcation analysis via PyRates + PyCoBi (AUTO-07p).

    Like ``BifurcationKitAdapter``, it renders one ``(Dynamics, Continuation)`` pair at a time and takes that pair's resolution from [`ContinuationAdapter`](#tvbo.adapters.base.ContinuationAdapter).
    """

    TIME_RUN = {
        "c": "ivp",
        "name": "time",
        "DS": 1e-4,
        "DSMIN": 1e-10,
        "DSMAX": 1.0,
        "EPSL": 1e-08,
        "EPSU": 1e-08,
        "EPSS": 1e-06,
        "NMX": 50000,
    }
    """The AUTO-07p initial-value run of PyRates's constants file (``c.ivp``), which integrates the model from its compiled initial state, ``PAR(14)`` its time; the parameter run starts on it (`start_run`)."""

    AUTO_STEP_CONSTANTS = {
        "DS": ("ds", float, 1e-2),
        "DSMIN": ("ds_min", float, 1e-8),
        "DSMAX": ("ds_max", float, 0.1),
        "NMX": ("max_steps", int, 2000),
    }
    """Each AUTO-07p constant a run takes from a continuation slot: the slot, its type, and the value where neither the continuation nor its parent declares it (AUTO-07p's own first step, DS = 1e-4, is too small)."""

    @classmethod
    def refuse_unrunnable(cls, model, continuation, name: str | None = None) -> None:
        """`ContinuationAdapter.refuse_unrunnable`, and a settle that declares ``initial_state.solver``: PyRates settles by AUTO-07p's own initial-value run (`TIME_RUN`), which integrates by no solver a continuation can name.

        Raises:
            ValueError: If *continuation* integrates to its start and declares a solver.
        """
        super().refuse_unrunnable(model, continuation, name)
        solver = getattr(cls.initial_state(continuation), "solver", None)
        if continuation is not None and solver is not None and cls.integrates_to_start(continuation):
            raise ValueError(
                f"continuation {name or getattr(continuation, 'name', '?')!r} settles by initial_state.solver {str(getattr(solver, 'method', solver))!r}, and "
                "pyrates-bifurcation settles by AUTO-07p's own initial-value run, which takes no solver. Drop the solver, or continue on "
                "auto-07p (SciPy solvers) or bifurcationkit (DifferentialEquations.jl solvers)."
            )

    @classmethod
    def start_run(cls, cont) -> tuple[dict, str]:
        """The keywords of the initial-value run *cont* starts from, and the label of the solution on it that the parameter run starts at.

        Where *cont* integrates to its start (`ContinuationAdapter.integrates_to_start`), the run stops at its first user point, ``PAR(14)`` equal to the ``initial_state`` duration (``UZ1``). Otherwise it takes one step, and the parameter run starts at its first point (``EP1``), the model's initial state as `ContinuationAdapter.start_dynamics` left it.
        """
        if cls.integrates_to_start(cont):
            return {**cls.TIME_RUN, "UZR": {14: float(cls.initial_state(cont).duration)}, "STOP": {"UZ1"}}, "UZ1"
        return {**cls.TIME_RUN, "NMX": 1}, "EP1"

    # ── Public API ───────────────────────────────────────────────────────

    def render_continuation(self, model, continuation, **kwargs) -> str:
        """Executable Python for the PyRates/PyCoBi bifurcation workflow of *continuation* on *model*, carrying *model*'s PyRates YAML as `run_one` compiles it."""
        fp = self._get_free_parameter(continuation, model)
        fp_name = fp["name"]
        p_min, p_max = fp["p_min"], fp["p_max"]
        pyrates_fp_name = _pyrates_param_name(model, fp_name)
        auto_kwargs = self._cont_to_auto_kwargs(
            continuation, pyrates_fp_name, p_min, p_max, bothside=self.bothside(continuation)
        )

        time_run, start_label = self.start_run(continuation)

        sv_names = list(model.state_variables.keys())
        yaml_literal = '"""' + self._pyrates_yaml(model).replace("\\", "\\\\").replace('"""', '\\"\\"\\"') + '"""'

        code = f'''\
import os, re, shutil, sys, tempfile, uuid
from pycobi import ODESystem
from pyrates import clear
from pyrates.frontend import CircuitTemplate

# PyRates YAML of the model, as its Fortran backend compiles it
yaml_content = {yaml_literal}
tmpdir = tempfile.mkdtemp(prefix="tvbo_pyrates_bif_")
pkg_name = f"_tvbo_prbif_{{uuid.uuid4().hex[:8]}}"
pkg_path = os.path.join(tmpdir, pkg_name)
os.makedirs(pkg_path, exist_ok=True)
open(os.path.join(pkg_path, "__init__.py"), "w").close()
with open(os.path.join(pkg_path, "model.yaml"), "w") as f:
    f.write(yaml_content)
sys.path.insert(0, tmpdir)

# Load circuit
circuit = CircuitTemplate.from_yaml(f"{{pkg_name}}.model.{model.name}_circuit")

# Generate Fortran + AUTO constants
circuit.get_run_func(
    func_name="tvbo_rhs", file_name="tvbo_bif",
    step_size=1e-4, auto=True, backend="fortran",
    solver="scipy", vectorize=False, float_precision="float64",
)
clear(circuit)

# Create PyCoBi ODESystem. PyRates emits parnames/unames, so PyCoBi keys solutions by variable name — populate only the inverse map, plus a name->PAR-index dict for numeric ICP resolution.
ode = ODESystem(eq_file="tvbo_bif", working_dir=None, init_cont=False)
param_idx = {{}}
with open("tvbo_bif.f90") as _f90:
    for m in re.finditer(r"args\\((\\d+)\\)\\s*=\\s*[^!]*!\\s*(\\S+)", _f90.read()):
        idx, name = int(m.group(1)), m.group(2)
        param_idx[name] = idx
        ode._var_map_inv[f"PAR({{idx}})"] = name

# Look up numeric ICP
icp = param_idx["{pyrates_fp_name}"]

# Initial-value run the parameter continuation starts on
t_sols, t_cont = ode.run(
    {self._format_auto_kwargs(time_run)}
)

# Parameter continuation: {fp_name} (mapped to {pyrates_fp_name})
p_sols, p_cont = ode.run(
    origin=t_cont, starting_point="{start_label}", name="param",
    {self._format_auto_kwargs(auto_kwargs)}
)

# Plot bifurcation diagram
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, {len(sv_names)}, figsize=({5 * len(sv_names)}, 5))
if {len(sv_names)} == 1:
    axes = [axes]
for i, sv in enumerate({sv_names!r}):
    ode.plot_continuation(f"PAR({{icp}})", sv, cont="param", ax=axes[i])
    axes[i].set_xlabel("{fp_name}")
    axes[i].set_ylabel(sv)
    axes[i].set_title(f"Bifurcation: {{sv}} vs {fp_name}")
plt.tight_layout()
plt.show()

# Cleanup
shutil.rmtree(tmpdir, ignore_errors=True)
for f in ["tvbo_bif.f90", "c.ivp"]:
    if os.path.exists(f):
        os.remove(f)
'''
        return code

    # ── Core workflow ────────────────────────────────────────────────────

    def run_one(self, model, cont, name, **kwargs) -> BifurcationResult:
        """Continue *cont* on *model* through PyRates and PyCoBi, with the periodic-orbit and codim-2 branches it declares."""
        from pycobi import ODESystem
        from pyrates import clear

        from tvbo.analysis.bifurcation import BifurcationResult

        # Resolve free parameter
        fp = self._get_free_parameter(cont, model)
        fp_name = fp["name"]
        p_min, p_max = fp["p_min"], fp["p_max"]
        names = pyrates_names(model, fortran=True)
        pyrates_fp_name = names[fp_name]

        # Build circuit from TVBO model
        circuit, tmpdir, pkg_name = self._load_circuit(model)

        try:
            # Generate Fortran + AUTO constants
            eq_file = "tvbo_bif"
            circuit.get_run_func(
                func_name="tvbo_rhs",
                file_name=eq_file,
                step_size=1e-4,
                auto=True,
                backend="fortran",
                solver="scipy",
                vectorize=False,
                float_precision="float64",
            )

            # Create PyCoBi ODESystem and populate its parameter mapping from the generated Fortran file (PyCoBi doesn't do this when constructed via eq_file= without params=)
            ode = ODESystem(eq_file=eq_file, working_dir=None, init_cont=False)
            state_var_names = list(model.state_variables.keys())
            param_idx = self._populate_var_map(ode, eq_file, state_var_names)

            # PyCoBi's _create_summary() crashes on NDIM=1 (KeyError: 'U(1)'); PyRates and AUTO are fine.
            if len(state_var_names) < 2:
                raise NotImplementedError(
                    f"The 'pyrates-bifurcation' backend cannot continue the "
                    f"1-D system '{getattr(model, 'name', '?')}' "
                    f"(state variables: {state_var_names}). "
                    f"PyCoBi's summary builder requires NDIM >= 2 and raises "
                    f"KeyError('U(1)') for scalar ODEs. "
                    f"For 1-D systems use the 'auto-07p' or "
                    f"'bifurcationkit.jl' backend instead."
                )

            # Numeric PAR index for the free parameter (for DataFrame extraction).
            icp = param_idx.get(pyrates_fp_name, pyrates_fp_name)

            time_run, start_label = self.start_run(cont)
            t_sols, t_cont = ode.run(**time_run)

            # PyCoBi maps the parameter's name through _var_map.
            auto_kwargs = self._cont_to_auto_kwargs(cont, pyrates_fp_name, p_min, p_max, bothside=self.bothside(cont))
            p_sols, p_cont = ode.run(
                origin=t_cont,
                starting_point=start_label,
                name="param",
                **auto_kwargs,
            )

            # Step 3: Run branch continuations (periodic orbits / codim-2)
            po_results = []
            codim2_results = []
            for branch in self.branches_of(cont).values():
                if self.is_codim2(branch, cont):
                    c2_res = self._run_codim2_branch(
                        ode,
                        p_cont,
                        branch,
                        cont,
                        pyrates_fp_name,
                        p_min,
                        p_max,
                        names=names,
                        model=model,
                        state_var_names=state_var_names,
                        icp=icp,
                        fp_name=fp_name,
                        param_idx=param_idx,
                    )
                    codim2_results.extend(c2_res)
                else:
                    po_res = self._run_branch(
                        ode,
                        p_cont,
                        branch,
                        cont,
                        pyrates_fp_name,
                        p_min,
                        p_max,
                    )
                    po_results.extend(po_res)

            # Build result (icp is the numeric index for DataFrame extraction)
            state_var_names = list(model.state_variables.keys())
            result = BifurcationResult.from_pycobi(
                ode=ode,
                cont_name="param",
                model=model,
                state_var_names=state_var_names,
                icp=icp,
                fp_name=fp_name,
                periodic_orbit_results=po_results,
                codim2_results=codim2_results,
            )

            clear(circuit)

        finally:
            # Cleanup temp package (but not working dir — AUTO needs it during run)
            if tmpdir in sys.path:
                sys.path.remove(tmpdir)
            modules_to_remove = [k for k in sys.modules if k.startswith(pkg_name)]
            for mod in modules_to_remove:
                del sys.modules[mod]
            shutil.rmtree(tmpdir, ignore_errors=True)

            # Cleanup AUTO-07p generated files
            for f in [f"{eq_file}.f90", "c.ivp"]:
                if os.path.exists(f):
                    os.remove(f)

        return result

    def _run_branch(self, ode, p_cont, branch, cont, icp_name, p_min, p_max):
        """Run a periodic-orbit branch from the Hopf points its `source_point` selects (`ContinuationAdapter.periodic_orbit_source`), warning for each one it cannot continue from."""
        hopf_index = self.periodic_orbit_source(branch)
        hopf_points = self.select_points(self._find_special_points(ode, "param", "HB"), hopf_index)

        bc = getattr(branch, "continuation", None)
        po_results = []

        for hp_label in hopf_points:
            try:
                po_kwargs = self._cont_to_auto_kwargs(
                    bc, icp_name, p_min, p_max, is_po=True, parent=cont, bothside=self.bothside(branch)
                )
                po_kwargs.setdefault("ISW", -1)  # Branch switching
                po_kwargs.setdefault("ISP", 2)
                po_kwargs.setdefault("IPS", 2)  # Periodic orbit
                po_kwargs.setdefault("NTST", 400)
                po_kwargs.setdefault("NCOL", 4)

                po_sols, po_cont = ode.run(
                    origin=p_cont if isinstance(p_cont, str) else "param",
                    starting_point=hp_label,
                    name=f"po_from_{hp_label}",
                    **po_kwargs,
                )
                po_results.append((f"po_from_{hp_label}", po_cont))
            except Exception as e:
                warnings.warn(
                    f"Periodic-orbit continuation {getattr(branch, 'name', '?')!r} from {hp_label} failed: {type(e).__name__}: {e}",
                    stacklevel=2,
                )

        return po_results

    def _run_codim2_branch(
        self,
        ode,
        p_cont,
        branch,
        cont,
        icp_name,
        p_min,
        p_max,
        *,
        names,
        model,
        state_var_names=None,
        icp=1,
        fp_name="param",
        param_idx=None,
    ):
        """Run a codim-2 continuation branch (fold or Hopf curve in 2-param space).

        Uses AUTO-07p's ``ISW=2`` (branch switching) with two free parameters (``ICP=[p1, p2]``) to trace a fold or Hopf curve in the (p1, p2) plane: ``p1`` the primary *cont* frees, named *icp_name* in the compiled Fortran, and ``p2`` the second `ContinuationAdapter.codim2_parameter` finds on *branch*, named there by *names* (`pyrates_names`) and bounded on *model* (`ContinuationAdapter.parameter_bounds`). Each curve carries ``p1`` in ``param`` and ``p2`` in ``param2``, and a source point it cannot be continued from is warned about.
        """
        from tvbo.analysis.bifurcation import BifurcationResult

        bc = branch.continuation
        fp2 = self.codim2_parameter(branch, cont)
        if fp2 is None:
            return []

        fp2_name = str(fp2.name)
        pyrates_fp2_name = names[fp2_name]
        p2_min, p2_max = self.parameter_bounds(fp2, model, f"branch {getattr(branch, 'name', None)!r}")
        icp2 = param_idx[pyrates_fp2_name]

        # AUTO labels a special point by its canonical code (LP, HB, BP).
        kind, index = self.codim2_source(branch)
        source_type = self.SOURCE_KINDS[kind]
        source_points = self.select_points(self._find_special_points(ode, "param", kind), index)
        if not source_points:
            return []

        # Build AUTO kwargs for codim-2
        c2_kwargs = self._cont_to_auto_kwargs(bc, icp_name, p_min, p_max, parent=cont, bothside=self.bothside(branch))
        # Override ICP to be [p1, p2] for codim-2
        c2_kwargs["ICP"] = [icp_name, pyrates_fp2_name]
        # ISW=2 for branch switching (codim-2 curve tracing)
        c2_kwargs["ISW"] = 2
        c2_kwargs["IPS"] = 1  # Equilibrium
        c2_kwargs["ILP"] = 0  # Don't detect folds again
        c2_kwargs["ISP"] = 2  # Detect bifurcations
        # AUTO bounds the principal parameter by RL0/RL1, so the second parameter's domain stops the curve.
        c2_kwargs["UZSTOP"] = {pyrates_fp2_name: [p2_min, p2_max]}

        results = []
        for sp_label in source_points:
            c2_name = f"codim2_{source_type}_{sp_label}"
            try:
                ode.run(
                    origin=p_cont if isinstance(p_cont, str) else "param",
                    starting_point=sp_label,
                    name=c2_name,
                    **c2_kwargs,
                )
            except Exception as e:
                warnings.warn(
                    f"Codim-2 continuation {getattr(branch, 'name', '?')!r} from {sp_label} failed: {type(e).__name__}: {e}",
                    stacklevel=2,
                )
                continue
            c2_res = BifurcationResult.from_pycobi(
                ode=ode,
                cont_name=c2_name,
                model=None,  # Not needed for codim-2 curves
                state_var_names=state_var_names,
                icp=icp,
                icp2=icp2,
                fp_name=fp_name,
            )
            c2_res._is_codim2 = True
            c2_res._fp2_name = fp2_name
            c2_res._ics_name = fp_name
            c2_res._source_type = source_type
            c2_res.name = self.codim2_curve_name(branch, sp_label)
            results.append(c2_res)

        return results

    def _find_special_points(self, ode, cont_name, sp_type):
        """Find special point labels from a PyCoBi continuation."""
        try:
            summary = ode.get_summary(cont_name)
            if summary is None or len(summary) == 0:
                return []
            if "bifurcation" not in summary.columns:
                return []
            points = []
            bif_col = summary["bifurcation"]
            count = 0
            for idx in summary.index:
                bif_val = str(bif_col.loc[idx]).strip()
                if bif_val == sp_type:
                    count += 1
                    points.append(f"{sp_type}{count}")
            return points
        except Exception:
            return []

    # ── Helpers ──────────────────────────────────────────────────────────

    def _get_free_parameter(self, cont, model):
        """The primary free parameter of *cont* and its bounds, as `ContinuationAdapter.parameter_bounds` resolves them."""
        from tvbo.utils import as_list

        fp_first = as_list(cont.free_parameters)[0]
        p_min, p_max = self.parameter_bounds(fp_first, model, f"continuation {getattr(cont, 'name', None)!r}")
        return {"name": str(fp_first.name), "p_min": p_min, "p_max": p_max}

    @staticmethod
    def _pyrates_yaml(model) -> str:
        """*model*'s PyRates YAML as the AUTO-07p continuation compiles it, through PyRates's Fortran backend, starting from each state variable's initial value."""
        from tvbo.codegen.pyrates import to_pyrates_yaml_string

        return to_pyrates_yaml_string(model, fortran=True, seed=None)

    def _load_circuit(self, model):
        """Load a PyRates CircuitTemplate from a TVBO Dynamics model."""
        from pyrates.frontend import CircuitTemplate

        from tvbo.adapters.pyrates import _patch_pyrates_networkx_backend

        # PyRates threads a ``backend`` kwarg into ComputeGraph that networkx >= 3.4's dispatch decorator intercepts; apply the shared dispatch patch (same one the main PyRates adapter uses) before the circuit is built and compiled.
        _patch_pyrates_networkx_backend()

        yaml_content = self._pyrates_yaml(model)

        tmpdir = tempfile.mkdtemp(prefix="tvbo_pyrates_bif_")
        pkg_name = f"_tvbo_prbif_{uuid.uuid4().hex[:8]}"
        pkg_path = os.path.join(tmpdir, pkg_name)
        os.makedirs(pkg_path, exist_ok=True)
        open(os.path.join(pkg_path, "__init__.py"), "w").close()

        yaml_path = os.path.join(pkg_path, "model.yaml")
        with open(yaml_path, "w") as f:
            f.write(yaml_content)

        sys.path.insert(0, tmpdir)

        model_name = getattr(model, "name", None) or "tvbo_model"
        circuit_name = f"{model_name}_circuit"
        circuit = CircuitTemplate.from_yaml(f"{pkg_name}.model.{circuit_name}")
        return circuit, tmpdir, pkg_name

    @staticmethod
    def _populate_var_map(ode, eq_file, state_var_names):
        """Recover the parameter name→PAR-index map from the generated .f90.

        Our systems are PyRates-generated, so AUTO-07p's c.* file carries ``parnames``/``unames`` and PyCoBi keys solutions by the variable *name* (``V``, ``I_``, …), not by ``U(i)``/``PAR(i)``. Populating the forward ``_var_map`` (name → ``("U", i)`` / ``("P", i)``) is therefore harmful:
        ``ODESystem.run`` maps every solution key through ``_map_var(…, "plot")`` and would rewrite those names to ``U(i)``/``PAR(i)``, which then miss in the name-keyed solution (``KeyError: 'U(1)'``). We only populate the
        *inverse* map (used by the result extractor to translate a ``PAR(i)`` /
        ``U(i)`` reference back to a name) and return ``{param_name: PAR_index}`` for numeric ICP resolution.

        Parses the Fortran ``stpnt`` subroutine's ``args(N) = value  ! name`` lines.
        """
        param_idx = {}
        f90_path = eq_file + ".f90"
        if not os.path.exists(f90_path):
            return param_idx

        with open(f90_path) as f:
            src = f.read()

        # Parse: args(4) = 0.0  ! I_
        pat = re.compile(r"args\((\d+)\)\s*=\s*[^!]*!\s*(\S+)")
        for m in pat.finditer(src):
            idx = int(m.group(1))
            name = m.group(2)
            param_idx[name] = idx
            ode._var_map_inv[f"PAR({idx})"] = name

        # State variables: U(1), U(2), ...
        if state_var_names:
            for i, sv in enumerate(state_var_names):
                ode._var_map_inv[f"U({i + 1})"] = sv

        return param_idx

    def _cont_to_auto_kwargs(self, cont, icp_name, p_min, p_max, is_po=False, parent=None, *, bothside):
        """Convert Continuation schema fields to AUTO-07p keyword arguments.

        Each setting *cont* leaves unset is *parent*'s: the steps and tolerances of `AUTO_STEP_CONSTANTS`, and the Newton settings of `ContinuationAdapter.auto_newton_constants`.

        Args:
            cont: The continuation whose settings are converted.
            icp_name: The PyRates-renamed parameter name. PyCoBi's ``_map_auto_kwargs`` resolves this to the correct numeric PAR index internally.
            p_min: Lower bound of the continued parameter.
            p_max: Upper bound of the continued parameter.
            is_po: Whether the run continues periodic orbits, which leaves the equilibrium constants out.
            parent: The continuation *cont* is a branch's nested continuation of, whose settings it takes where it leaves them unset (`ContinuationAdapter.setting`), or ``None``.
            bothside: Whether to continue in both directions (`ContinuationAdapter.bothside`).
        """
        kw = {}
        kw["ICP"] = icp_name
        kw["RL0"] = p_min
        kw["RL1"] = p_max
        kw["bidirectional"] = bool(bothside)

        if not is_po:
            kw["IPS"] = 1  # Equilibrium continuation
            kw["ILP"] = 1  # Detect fold bifurcations
            kw["ISP"] = 2  # Full automatic bifurcation detection
            kw["ISW"] = 1  # Normal continuation

        for key, (slot, cast, default) in self.AUTO_STEP_CONSTANTS.items():
            value = self.setting(slot, cont, parent)
            kw[key] = cast(default if value is None else value)

        # AUTO-07p's own Newton constants where undeclared; PyRates's time-integration values (ITMX=2, NWTN=2) lose folds.
        kw.update(self.auto_newton_constants(cont, parent), NWTN=3)

        # Additional standard settings
        kw.setdefault("NTST", 400)
        kw.setdefault("NCOL", 4)
        kw.setdefault("IAD", 3)
        kw.setdefault("IADS", 1)
        kw.setdefault("NPR", 10)
        # EPSS is how precisely AUTO locates a special point; ``tol_stability`` bounds an eigenvalue's real part instead.
        kw.setdefault("EPSS", 1e-6)

        return kw

    @staticmethod
    def _format_auto_kwargs(kw):
        """Format AUTO kwargs dict as a string for rendered code."""
        lines = []
        for k, v in kw.items():
            if isinstance(v, bool):
                lines.append(f"{k}={v}")
            elif isinstance(v, str):
                lines.append(f'{k}="{v}"')
            else:
                lines.append(f"{k}={v}")
        return ",\n    ".join(lines)
