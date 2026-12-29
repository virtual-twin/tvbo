"""A model of higher order as a first-order one, its order lowered by ModelingToolkit.jl.

A tool that integrates first-order equations only cannot run ``d²x/dt² = f``. `first_order` writes the model as ModelingToolkit.jl code, has ``mtkcompile`` introduce the auxiliary states and reads the compiled equations back, so the model that returns runs on every tool.
"""

from __future__ import annotations

import re
from copy import deepcopy

from tvbo.generate.backends.modelingtoolkit.adapter import ModelingToolkitAdapter

_COEFFICIENT = re.compile(r"(?<![\w.])(\d+\.?\d*(?:e[+-]?\d+)?)(?=[^\W\d]|\()")
"""A number Julia prints in front of what it multiplies, as in ``2x``."""


def first_order(system):
    """*system*, a model or an experiment over one, with the equations of its model lowered to first order; *system* is left as it was.

    The model takes the name ``<name>_FirstOrder``, and each state ModelingToolkit.jl introduces opens on the declared derivative of the state it is the derivative of, else on 0. An experiment keeps its other settings. It runs Julia.
    """
    from tvbo.specify.datamodel import Dynamics, SimulationExperiment

    if isinstance(system, Dynamics):
        return _lowered(system, _compiled_equations(SimulationExperiment(dynamics=system)))
    dynamics = _lowered(system.dynamics, _compiled_equations(system))
    return system.copy(dynamics=dynamics, model=dynamics.name)


def _compiled_equations(experiment) -> dict:
    """The right-hand side of each first-order equation ``mtkcompile`` makes of *experiment*'s model, by the state it is the derivative of."""
    from tvbo.run.runtimes.julia import evaluate

    lines = ModelingToolkitAdapter(experiment).render().splitlines()
    compiled = next(i for i, line in enumerate(lines) if "mtkcompile" in line)
    evaluate("\n".join(lines[: compiled + 1]))
    states, parameters = list(evaluate("string.(unknowns(sys))")), list(evaluate("string.(parameters(sys))"))
    sides = [
        [str(evaluate(f"string(equations(sys)[{i}].{side})")) for side in ("lhs", "rhs")]
        for i in range(1, int(evaluate("length(equations(sys))")) + 1)
    ]
    return dict(_equation(lhs, rhs, states, parameters) for lhs, rhs in sides)


def _python_name(name: str) -> str:
    """The name of a ModelingToolkit.jl state without its argument and with the auxiliary marker spelled as an identifier: ``xˍt(t)`` as ``x_t``."""
    return name.replace("(t)", "").replace("\u02cd", "_")


def _equation(lhs: str, rhs: str, states: list[str], parameters: list[str]) -> tuple:
    """The state and the SymPy right-hand side of one compiled equation, ``Differential(t, 1)(x(t))`` and ``sigma*(y(t) - x(t))`` as Julia prints them."""
    from sympy import Symbol

    from tvbo.specify.equations.text import parse_expr

    for state in states:
        rhs = rhs.replace(state, _python_name(state))
    rhs = _COEFFICIENT.sub(r"\1*", rhs).replace("^", "**")
    names = {name: Symbol(name) for name in [*parameters, *map(_python_name, states)]}
    state = re.search(r"\)\((\w+)\(t\)\)", lhs)
    return _python_name(state[1] if state else lhs), parse_expr(rhs, local_dict=names)


def _lowered(dynamics, equations: dict):
    """A copy of *dynamics* whose states are the first-order *equations*, a right-hand side per state, one record added for each state it does not declare."""
    from tvbo.specify.datamodel import Equation, StateVariable

    lowered = deepcopy(dynamics)
    lowered.name = f"{dynamics.name}_FirstOrder"
    lowered.description = f"First-order equivalent of {dynamics.name} (lowered via MTK)."
    for name, rhs in equations.items():
        equation = Equation(lhs=f"Derivative({name}, t)", rhs=str(rhs))
        if name in lowered.state_variables:
            state = lowered.state_variables[name]
            state.equation.lhs, state.equation.rhs = equation.lhs, equation.rhs
            state.equation_order = 1
            state.derivative_initial_value = None
        else:
            lowered.state_variables[name] = StateVariable(
                name=name,
                equation=equation,
                equation_type="differential",
                equation_order=1,
                initial_value=_opening_value(name, dynamics),
                variable_of_interest=False,
                description="Auxiliary variable introduced by MTK",
            )
    return lowered


def _opening_value(name: str, dynamics) -> float:
    """What the state *name* ModelingToolkit.jl added opens on: for ``x_t`` the derivative `x` declares to start with, else 0."""
    of, _, order = name.partition("_t")
    declared = getattr(dynamics.state_variables.get(of), "derivative_initial_value", None)
    return declared if name == f"{of}_t" and declared is not None else 0.0
