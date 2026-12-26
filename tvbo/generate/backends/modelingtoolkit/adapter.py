"""Standalone ModelingToolkit.jl backend adapter for SimulationExperiment.

Pure MTK adapter using @component + mtkcompile + ODEProblem + solve.
No dependency on NetworkDynamics.jl.

Key capability: symbolic round-trip.  tvbo's SymPy equations are rendered to MTK Julia code, MTK's ``mtkcompile`` performs structural transformations (e.g. higher-order ODE lowering), and the resulting equations are extracted back into SymPy.
"""

from __future__ import annotations

import re
from copy import deepcopy

from tvbo.generate.backends.base import BaseAdapter


class ModelingToolkitAdapter(BaseAdapter):
    """Writes a `SimulationExperiment` in pure ModelingToolkit.jl, and lowers its equations through ``mtkcompile``.

    Uses @component syntax (MTK v11+), mtkcompile, ODEProblem, and solve.

    Accepts ``Dynamics``, ``SimulationExperiment``, or no argument::

        adapter = ModelingToolkitAdapter()              # empty, set .experiment later
        adapter = ModelingToolkitAdapter(dynamics)      # wraps in minimal experiment
        adapter = ModelingToolkitAdapter(exp)            # full experiment
    """

    TEMPLATE = "tvbo-mtk-experiment.jl.mako"

    def __init__(self, source=None):
        from tvbo.specify.datamodel import Dynamics, SimulationExperiment

        if source is None:
            self.experiment = None
            self._input_dynamics = None
            return
        if isinstance(source, Dynamics):
            self._input_dynamics = source
            source = SimulationExperiment(dynamics=source)
        else:
            self._input_dynamics = None
        super().__init__(source)

    # ── Symbolic round-trip ────────────────────────────────────────────

    def lower(self, source=None, returns="auto", **kwargs):
        """Lower higher-order ODEs via MTK's ``mtkcompile``.

        Performs a symbolic round-trip: tvbo → MTK Julia → mtkcompile → lowered first-order SymPy equations, optionally wrapped back into a tvbo ``Dynamics`` or ``SimulationExperiment``.

        Parameters
        ----------
        source : Dynamics | SimulationExperiment, optional
            The system to lower. Can also be set at init time.
        returns : str
            What to return:

            - ``"sympy"`` — dict of SymPy equations, unknowns, parameters
            - ``"dynamics"`` — tvbo ``Dynamics`` with lowered equations
            - ``"experiment"`` — tvbo ``SimulationExperiment`` with lowered dynamics
            - ``"auto"`` (default) — same type as the input: ``Dynamics`` if given ``Dynamics``, ``SimulationExperiment`` if given an experiment, ``"sympy"`` if empty.

        Returns:
        -------
        dict | Dynamics | SimulationExperiment
        """
        from tvbo.specify.datamodel import Dynamics, SimulationExperiment

        # Accept source at call time — set up adapter state
        if source is not None:
            if isinstance(source, Dynamics):
                self._input_dynamics = source
                self.experiment = SimulationExperiment(dynamics=source)
            else:
                self._input_dynamics = None
                self.experiment = source

        result = self._lower_sympy(**kwargs)

        # Resolve "auto" based on what was passed to __init__
        if returns == "auto":
            if self._input_dynamics is not None:
                returns = "dynamics"
            elif self.experiment is not None:
                returns = "experiment"
            else:
                returns = "sympy"

        if returns == "sympy":
            return result

        if returns in ("dynamics", "experiment"):
            dyn = self._apply_lowered(result)
            if returns == "dynamics":
                return dyn
            return self.experiment.copy(dynamics=dyn, model=dyn.name)

        raise ValueError(f"Unknown returns={returns!r}. Use 'sympy', 'dynamics', 'experiment', or 'auto'.")

    # ── Internal helpers for lower() ──────────────────────────────────

    def _lower_sympy(self, **kwargs):
        """Run MTK round-trip, return raw dict of SymPy equations."""
        from tvbo.run.runtimes.julia import evaluate

        # 1. Render & execute the model (up to mtkcompile)
        code = self.render_code(**kwargs)

        # Only keep code up to (and including) the mtkcompile line — we don't need ODEProblem / solve / plot for equation extraction.
        lines = []
        for line in code.splitlines():
            lines.append(line)
            if "mtkcompile" in line:
                break
        evaluate("\n".join(lines))

        # 2. Extract from compiled system
        n_eqs = int(evaluate("length(equations(sys))"))
        param_names = list(evaluate("string.(parameters(sys))"))
        unknown_strs = list(evaluate("string.(unknowns(sys))"))

        # 3. Parse each equation RHS back to SymPy
        equations = {}
        for i in range(1, n_eqs + 1):
            lhs_str = str(evaluate(f"string(equations(sys)[{i}].lhs)"))
            rhs_str = str(evaluate(f"string(equations(sys)[{i}].rhs)"))
            var_name, eq = _parse_mtk_equation(
                lhs_str,
                rhs_str,
                unknown_strs,
                param_names,
            )
            equations[var_name] = eq

        # Variable names cleaned for Python
        unknowns = [_mtk_to_python_name(s.replace("(t)", "")) for s in unknown_strs]

        return {
            "equations": equations,
            "unknowns": unknowns,
            "parameters": param_names,
        }

    def _apply_lowered(self, lowered):
        """Apply lowered equations onto a deepcopy of the original Dynamics."""
        from tvbo.specify.datamodel import Equation, StateVariable

        original = self.experiment.dynamics
        dyn = deepcopy(original)
        dyn.name = f"{original.name}_FirstOrder"
        dyn.description = f"First-order equivalent of {original.name} (lowered via MTK)."

        # Update existing state variables with lowered equations
        for name, eq in lowered["equations"].items():
            if name in dyn.state_variables:
                sv = dyn.state_variables[name]
                sv.equation.lhs = str(eq.lhs)
                sv.equation.rhs = str(eq.rhs)
                sv.equation_order = 1
                sv.derivative_initial_value = None
            else:
                # Auxiliary variable introduced by MTK (e.g. x_t for dx/dt)
                init_val = _infer_aux_initial_value(name, original)
                sv = StateVariable(
                    name=name,
                    equation=Equation(
                        lhs=str(eq.lhs),
                        rhs=str(eq.rhs),
                    ),
                    equation_type="differential",
                    equation_order=1,
                    initial_value=init_val,
                    variable_of_interest=False,
                    description="Auxiliary variable introduced by MTK",
                )
                dyn.state_variables[name] = sv

        return dyn


# ── Helpers for parsing MTK equation strings to SymPy ───────────────


def _mtk_to_python_name(name: str) -> str:
    """Convert MTK's Unicode auxiliary names to Python-safe names.

    ``xˍt`` → ``x_t``, ``xˍtt`` → ``x_tt``, etc.
    """
    return name.replace("\u02cd", "_")


def _parse_mtk_equation(lhs_str, rhs_str, unknown_strs, param_names):
    """Parse a single MTK equation string pair into a SymPy Eq.

    Parameters
    ----------
    lhs_str : str
        LHS from Julia, e.g. ``"Differential(t, 1)(x(t))"``.
    rhs_str : str
        RHS from Julia, e.g. ``"sigma*(-x(t) + y(t))"``.
    unknown_strs : list[str]
        Unknown names from Julia, e.g. ``["x(t)", "xˍt(t)", ...]``.
    param_names : list[str]
        Parameter names from Julia.

    Returns:
    -------
    tuple[str, sympy.Eq]
        ``(python_var_name, Eq(Derivative(var, t), rhs_expr))``.
    """
    from sympy import Derivative, Eq, Symbol

    from tvbo.specify.equations.text import parse_expr

    # Extract variable name from LHS: "Differential(t, 1)(x(t))" -> "x"
    m = re.search(r"\)\((\w+)\(t\)\)", lhs_str)
    var_name_jl = m.group(1) if m else lhs_str
    var_name = _mtk_to_python_name(var_name_jl)

    # Build local_dict for SymPy parsing
    local_dict = {}
    for p in param_names:
        local_dict[p] = Symbol(p)
    for u_str in unknown_strs:
        u_jl = u_str.replace("(t)", "")
        u_py = _mtk_to_python_name(u_jl)
        local_dict[u_py] = Symbol(u_py)

    # Clean RHS: strip "(t)" from variables, convert Unicode names
    rhs_clean = rhs_str
    for u_str in unknown_strs:
        u_jl = u_str.replace("(t)", "")
        u_py = _mtk_to_python_name(u_jl)
        rhs_clean = rhs_clean.replace(u_str, u_py)

    t = Symbol("t")
    rhs_expr = parse_expr(rhs_clean, local_dict=local_dict)
    eq = Eq(Derivative(Symbol(var_name), t), rhs_expr)

    return var_name, eq


def _infer_aux_initial_value(var_name, original):
    """Infer initial values for MTK-introduced auxiliary variables."""
    if "_t" in var_name:
        base = var_name.split("_t", 1)[0]
        base_sv = original.state_variables[base] if base in original.state_variables else None
        if base_sv is not None:
            deriv_init = getattr(base_sv, "derivative_initial_value", None)
            if var_name == f"{base}_t" and deriv_init is not None:
                return deriv_init
    return 0.0
