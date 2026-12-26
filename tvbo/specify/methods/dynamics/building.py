"""A model written in Python, one element after another."""

from __future__ import annotations

from sympy import Eq

from tvbo.specify.methods._runtime import datamodel_module


class Building:
    """`add_…`, which puts one element into a model and returns the model, so calls chain.

    An equation is a string, a SymPy equation or expression, or an `Equation`, and a domain a `Range`, a tuple ``(lo, hi)`` or ``(lo, hi, step)``, or a mapping with those keys. `None` leaves a slot unset.
    """

    def _add(self, collection: str, kind: str, name, equation=None, **slots):
        """*name* in *collection* as a record of the class *kind*, over any of that name, with *equation* for it and the *slots* that are given."""
        slots = {key: value for key, value in slots.items() if value is not None}
        if equation is not None:
            slots["equation"] = _equation(equation, str(name))
        getattr(self, collection)[str(name)] = getattr(datamodel_module(), kind)(name=str(name), **slots)
        return self

    def add_parameter(self, name: str, value=None, unit=None, description=None, domain=None, definition=None, symbol=None):
        """Add a parameter with its *value*."""
        return self._add(
            "parameters",
            "Parameter",
            name,
            value=value,
            unit=unit,
            description=description,
            domain=_range(domain),
            definition=definition,
            symbol=symbol,
        )

    def add_state_variable(
        self,
        name: str,
        equation=None,
        *,
        description=None,
        domain=None,
        boundaries=None,
        initial_value: float | None = 0.1,
        unit=None,
        coupling_variable: bool = False,
        stimulation_variable: bool | None = None,
        symbol=None,
    ):
        """Add a state variable, *equation* being the right-hand side of its time derivative, and a parameter of value 1 for every name the equation reads that the model does not declare.

        Args:
            name: Its name.
            equation: Its time derivative.
            description: What it stands for.
            domain: The range it is valid in, which a run draws its opening value from where *boundaries* are given too.
            boundaries: The range a run clamps it to.
            initial_value: What it opens on.
            unit: Its unit.
            coupling_variable: Whether a network transmits it.
            stimulation_variable: Whether a stimulus acts on it.
            symbol: How it is displayed.
        """
        from tvbo.specify.sources.ontology import fold_range_boundaries

        valid, distribution = fold_range_boundaries(_range(domain), _range(boundaries))
        self._add(
            "state_variables",
            "StateVariable",
            name,
            equation,
            description=description,
            domain=valid,
            distribution=distribution,
            initial_value=initial_value,
            unit=unit,
            coupling_variable=coupling_variable,
            stimulation_variable=stimulation_variable,
            symbol=symbol,
        )
        self.update_parameters_from_equations()
        return self

    def add_derived_variable(self, name: str, expression=None, *, conditionals=None, unit=None, description=None, symbol=None):
        """Add a variable computed from others at every step, by *expression* or by *conditionals*, pairs of an expression and the condition it holds under."""
        equation = _equation(expression, str(name))
        if conditionals:
            equation.conditionals = [
                datamodel_module().ConditionalBlock(condition=str(condition), expression=str(value))
                for value, condition in conditionals
            ]
        return self._add(
            "derived_variables", "DerivedVariable", name, equation, unit=unit, description=description, symbol=symbol
        )

    def add_derived_parameter(self, name: str, expression=None, *, unit=None, description=None, symbol=None):
        """Add a parameter computed from others."""
        return self._add(
            "derived_parameters", "DerivedParameter", name, expression, unit=unit, description=description, symbol=symbol
        )

    def add_function(self, name: str, expression=None, *, arguments=(), description=None, definition=None):
        """Add a function of *arguments*, names or a mapping of names to `Argument`, that the model's equations call by *name*."""
        given = arguments if isinstance(arguments, dict) else dict.fromkeys(arguments)
        arguments = {str(key): value or datamodel_module().Argument(name=str(key)) for key, value in given.items()}
        return self._add(
            "functions", "Function", name, expression, arguments=arguments, description=description, definition=definition
        )

    def add_coupling_input(self, name: str, description=None, dimension: int = 1, keys=None):
        """Add an input a network fills, in place of a parameter of that name."""
        self.parameters.pop(str(name), None)
        return self._add(
            "coupling_inputs", "CouplingInput", name, description=description, dimension=dimension, keys=keys or []
        )

    def add_output(self, name: str, expression=None, *, unit=None, description=None):
        """Add a derived variable that a run records."""
        self._add("derived_variables", "DerivedVariable", name, expression, unit=unit, description=description)
        self.output = list(dict.fromkeys([*(self.output or []), str(name)]))
        return self

    def update_parameters_from_equations(self, default_value: float = 1.0) -> list[str]:
        """Declare each name the equations read and the model does not, as a parameter of *default_value*, and take away each parameter that names another element by now; returns the names added."""
        equations = [equation for group in self.get_equations(format="dict").values() for equation in group]
        elements = {"t"}.union(
            map(str, self.state_variables),
            map(str, self.derived_variables),
            map(str, self.derived_parameters),
            map(str, self.coupling_inputs),
            map(str, self.output or []),
            *(map(str, function.arguments) for function in self.functions.values()),
        )
        for name in [name for name in self.parameters if str(name) in elements]:
            del self.parameters[name]
        read = {str(s) for eq in equations for side in (eq.lhs, eq.rhs) for s in getattr(side, "free_symbols", ())}
        added = sorted(read - elements - set(map(str, self.parameters)))
        for name in added:
            self.add_parameter(name, value=float(default_value))
        return added


def _equation(expression, lhs: str):
    """*expression* as an `Equation` of *lhs*, unless it states its own left side."""
    if isinstance(expression, datamodel_module().Equation):
        return expression
    if isinstance(expression, Eq):
        return datamodel_module().Equation(lhs=str(expression.lhs), rhs=str(expression.rhs))
    return datamodel_module().Equation(lhs=lhs, rhs=expression)


def _range(domain):
    """*domain* as a `Range`, None for None."""
    if domain is None or isinstance(domain, datamodel_module().Range):
        return domain
    stated = domain if isinstance(domain, dict) else dict(zip(("lo", "hi", "step"), domain, strict=False))
    return datamodel_module().Range(**{key: value for key, value in stated.items() if value is not None})
