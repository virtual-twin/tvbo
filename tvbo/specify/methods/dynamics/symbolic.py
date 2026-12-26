"""A model's equations as SymPy objects, and rendered one by one."""

from __future__ import annotations


class SymbolicLayer:
    """The questions a model answers about its equations.

    The equations live on a [`SymbolicSystem`](#tvbo.specify.equations.system.SymbolicSystem), one per model, held under a private attribute: the generated class accepts one without a slot and does not serialize it.
    """

    @property
    def symbolic_system(self):
        """This model's [`SymbolicSystem`](#tvbo.specify.equations.system.SymbolicSystem), built once and kept.

        A layer holds the model it was built for, so one that arrived on another model is discarded and rebuilt: `copy.copy`, Pydantic's `model_copy` and unpickling all carry the attribute across, and a carried layer would answer the clone's questions about the original.
        """
        system = self.__dict__.get("_symbolic_system")
        if system is None or system.model is not self:
            from tvbo.specify.equations.system import SymbolicSystem

            system = SymbolicSystem(self)
            object.__setattr__(self, "_symbolic_system", system)
        return system

    def get_symbolic_elements(self, include_time_symbol: bool = True, time_dependent: bool = False):
        """The symbol table this model's expressions are parsed against, a copy a caller may adapt ([`SymbolicSystem.scope`](#tvbo.specify.equations.system.SymbolicSystem.scope))."""
        return self.symbolic_system.scope(include_time_symbol=include_time_symbol, time_dependent=time_dependent)

    def in_dependency_order(self, collection: str):
        """*collection* ordered so each member follows what it reads, which is what a backend emitting straight-line code iterates ([`SymbolicSystem.in_dependency_order`](#tvbo.specify.equations.system.SymbolicSystem.in_dependency_order))."""
        return self.symbolic_system.in_dependency_order(collection)

    def get_equations(self, format: str = "metadata", evaluate: bool = True):
        """The model's equations as SymPy `Eq` objects: derived parameters, functions, derived variables, state equations (as time derivatives, or plain maps for discrete systems), and output transformations.

        Args:
            format: `"dict"` groups the equations by category, `"state-equations"` returns only those by variable name, and any other value a flat mapping of variable name to `Eq`.
            evaluate: Let SymPy evaluate the right-hand sides, or preserve the authored term order.

        Raises:
            ValueError: If an entry in `output` names neither a derived nor a state variable.
        """
        form = self.symbolic_system.form(evaluate=evaluate)
        if format == "state-equations":
            return dict(form["state-equations"])
        if format == "dict":
            return {group: list(equations.values()) for group, equations in form.items()}
        return {name: equation for group in form.values() for name, equation in group.items()}

    @property
    def symbolic(self):
        """The full symbolic system, its variables functions of time ([`SymbolicSystem.view`](#tvbo.specify.equations.system.SymbolicSystem.view)).

        Example:
            ```python
            model.symbolic['state']    # [Eq(Derivative(theta(t), t), I + omega)]
            model.symbolic['derived']  # [Eq(signal(t), sin(theta(t)))]
            model.symbolic['units']    # {omega: 'per_ms', I: None}
            ```
        """
        return self.symbolic_system.view()

    @property
    def keyed_parameters(self):
        """Each parameter's symbol mapped to its value, to substitute into what `get_equations` returns ([`SymbolicSystem.keyed_parameters`](#tvbo.specify.equations.system.SymbolicSystem.keyed_parameters))."""
        return self.symbolic_system.keyed_parameters()

    def symbol_map(self):
        """The displayed symbols a report prints, ``{identifier Symbol: LaTeX str}`` ([`SymbolicSystem.symbol_map`](#tvbo.specify.equations.system.SymbolicSystem.symbol_map))."""
        return self.symbolic_system.symbol_map()

    def symbolic_rhs(self, obj, evaluate: bool = True):
        """The parsed right-hand side of one of this model's elements, or the `Equation` of *obj* itself where the model does not declare it (a stimulus, a caller's own element).

        *evaluate* must match what the caller prints with: SymPy canonicalises `a + V*b + c*V**2` out of the order its author wrote it in, so a backend that preserves the term order needs the unevaluated form.
        """
        name = str(getattr(obj, "name", None) or "")
        if name:
            for group in self.symbolic_system.form(evaluate=evaluate).values():
                if name in group:
                    return group[name].rhs
        return obj.equation

    def render_equation(self, obj, format="latex", inline_functions=False, **kwargs):
        """The equation of *obj*, a variable, parameter or function of the model, as a string.

        Args:
            obj: A model element exposing an `equation`.
            format: Output format, e.g. `"latex"`, `"numpy"`, `"julia"`.
            inline_functions: Write the bodies of the model's functions in place of calls to them.
            **kwargs: Forwarded to `tvbo.generate.printing.code.render_equation`.
        """
        from tvbo.generate.printing.code import render_equation

        return self._printed(render_equation, obj, format, inline_functions, kwargs)

    def render_equation_cse(self, obj, format="numpy", inline_functions=False, **kwargs):
        """The equation of *obj* as ``(setup, final)``, a list of ``(name, expression)`` assignments and the expression to return, so that an interpreted backend evaluates each shared part once (`tvbo.generate.printing.code.render_equation_cse`)."""
        from tvbo.generate.printing.code import render_equation_cse

        return self._printed(render_equation_cse, obj, format, inline_functions, kwargs)

    def _printed(self, printer, obj, format, inline_functions, options):
        """*obj*'s equation by *printer*, given the model's symbols and its functions, as calls or as bodies to put in their place."""
        from tvbo.specify.equations.expression import function_bodies

        bodies = function_bodies(self) if inline_functions else None
        return printer(
            self.symbolic_rhs(obj, evaluate=not options.get("preserve_order", False)),
            local_dict=self.get_symbolic_elements(),
            format=format,
            user_functions={} if bodies else {str(name): str(name) for name in self.functions},
            inline_funcs=bodies,
            **options,
        )

    def fill_in_equations(self, **values):
        """The model's equations with the parameters' values in them, then *values*, by name, and 0 for every coupling input, as for the equilibria of a single node."""
        from tvbo.specify.equations.text import mathematical_values

        filled = mathematical_values({**self.keyed_parameters, **values, **dict.fromkeys(self.coupling_inputs, 0)})
        return [equation.subs(filled) for equation in self.get_equations().values()]

    def get_dependency_tree(self, include_state_equations: bool = False, through_functions: bool = False):
        """The graph of what each equation reads, with an edge from each symbol to the quantity whose equation uses it.

        Args:
            include_state_equations: Take the state equations in. In a discrete system an algebraic variable and the states read each other within one step, which is a cycle.
            through_functions: Make each function of the model one node between what its calls are given and the equations that call it; otherwise a call counts as the symbols of its arguments.
        """
        from tvbo.specify.equations.dependencies import dependency_tree

        groups = ["derived-parameters", "functions", "derived-variables"]
        if include_state_equations:
            groups.append("state-equations")
        equations = self.get_equations(format="dict")
        return dependency_tree([eq for group in groups for eq in equations[group]], through_functions=through_functions)
