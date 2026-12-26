"""What a `Dynamics` does, on every `Dynamics` however it was built.

Attached through [`DynamicsMethods`](dynamics.qmd), so a model loaded through LinkML, validated through Pydantic or resolved onto an edge answers the same questions as one built by hand. There is no runtime subclass to promote a record into: the methods are on the generated class itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sympy import Eq, Symbol

from tvbo.specify.equations.text import mathematical_values
from tvbo.specify.methods._runtime import Copyable, Shared, _dm

if TYPE_CHECKING:
    import owlready2

    from tvbo.run.results.continuation import BifurcationResult
    from tvbo.specify.datamodel import Dynamics


class _Lazy:
    """A module imported on first attribute access.

    This mixin is a base of the generated `Dynamics`, so whatever it imports at module scope is paid for by every ``import tvbo.specify.datamodel`` — including the JAX and codegen processes that never plot or query the ontology. The tvbo half would also close an import cycle, since the generated module is what imports this one.
    """

    def __init__(self, name: str):
        self._name = name

    def __getattr__(self, attribute):
        import importlib

        return getattr(importlib.import_module(self._name), attribute)


data_types = _Lazy("tvbo.run.results.types")
expression = _Lazy("tvbo.specify.equations.expression")
nx = _Lazy("networkx")
ontology = _Lazy("tvbo.explore.ontology.owl")
datamodel = _Lazy("tvbo.specify.datamodel")
from_ontology = _Lazy("tvbo.specify.sources.ontology")
dependencies = _Lazy("tvbo.specify.equations.dependencies")
values = _Lazy("tvbo.specify.elaboration.values")
plt = _Lazy("matplotlib.pyplot")
query = _Lazy("tvbo.explore.ontology.query")


class DynamicsRuntime(Shared, Copyable):
    """Construction, simulation and plotting for a model."""

    COLLECTION = "dynamics"

    # Factory constructors
    @classmethod
    def from_ontology(cls, ontoclass: owlready2.ThingClass | str, **kwargs):
        """Create a model populated from an ontology class.

        Args:
            ontoclass: An owlready2 model class, or a label string that is resolved against the `NeuralMassModel` ontology branch.
            **kwargs: Extra fields forwarded to the constructor and ontology population.

        Returns:
            A populated instance.
        """
        if isinstance(ontoclass, str):
            ontoclass = query.label_search(ontoclass, root_class="NeuralMassModel", exact_match=["label"])[0]
        inst = cls(name=ontoclass.name, **kwargs)
        from_ontology.populate_from_ontology(inst, ontoclass, **kwargs)
        return inst

    @classmethod
    def from_pyrates(cls, path: str, operator_key: str | None = None) -> Dynamics:
        """Load a Dynamics model from a PyRates YAML template file.

        Parameters
        ----------
        path : str
            Path to PyRates YAML file.
        operator_key : str, optional
            Name of the specific OperatorTemplate to load (without _op suffix).
            If None, loads the first OperatorTemplate found.
            Use SimulationExperiment.from_pyrates() to load all operators.

        Returns:
        -------
        Dynamics
            New Dynamics instance populated from the PyRates template.

        Example:
        -------
        >>> model = Dynamics.from_pyrates("jansen_rit.yaml")
        >>> # Load specific operator from multi-operator file
        >>> tsodyks = Dynamics.from_pyrates("synaptic_plasticity.yaml", operator_key="tsodyks")
        """
        from tvbo.generate.backends.pyrates.circuit import from_pyrates_yaml

        data = from_pyrates_yaml(path, operator_key=operator_key)
        return cls(**data)

    @classmethod
    def list_db(cls, model_type: str | None = None) -> list[str]:
        """List available models in the tvbo database.

        Parameters
        ----------
        model_type : str, optional
            Filter by model category.  Valid values: ``mean_field``,
            ``neural_mass``, ``phase_oscillator``, ``phenomenological``,
            ``spiking``, ``generic``, ``field``.

        Examples:
        --------
        >>> Dynamics.list_db()                           # all models
        >>> Dynamics.list_db(model_type='mean_field')    # mean-field only
        >>> Dynamics.list_db(model_type='spiking')       # spiking models
        """
        from tvbo.explore.database import list_entries_with_metadata

        if model_type is None:
            return super().list_db()
        rows = list_entries_with_metadata("Dynamics")
        return sorted(r["name"] for r in rows if r.get("model_type") == model_type)

    @classmethod
    def db_overview(cls, model_type: str | None = None):
        """Return a pandas DataFrame summarising the Dynamics database.

        Columns: ``name``, ``model_type``, ``system_type``, ``description``.

        Parameters
        ----------
        model_type : str, optional
            If given, only show models of that category.

        Examples:
        --------
        >>> Dynamics.db_overview()
        >>> Dynamics.db_overview(model_type='neural_mass')
        """
        import pandas as pd

        from tvbo.explore.database import list_entries_with_metadata

        rows = list_entries_with_metadata("Dynamics")
        if model_type is not None:
            rows = [r for r in rows if r.get("model_type") == model_type]
        df = (
            pd.DataFrame(
                [
                    {
                        "name": r.get("name", ""),
                        "model_type": r.get("model_type", ""),
                        "system_type": r.get("system_type", "continuous"),
                        "description": (r.get("description") or "")[:80],
                    }
                    for r in rows
                ]
            )
            .sort_values(["model_type", "name"])
            .reset_index(drop=True)
        )
        return df

    def __repr__(self) -> str:
        return f"{self.name} - {len(self.parameters)} parameters and {len(self.state_variables)} state variables"

    @property
    def ontology(self):
        """The ontology class matching this model's name, or `None` if it is not a known neural mass model."""
        return from_ontology.ontology_class(getattr(self, "name", None))

    def _sequence(self, slot: str) -> list:
        """*slot*'s list, created if this form left it unset.

        The list-valued counterpart of [`_collection`](#_collection): the Pydantic model defaults ``output`` to ``None``, so a builder that assumed a list raised ``argument of type 'NoneType' is not iterable`` on that form.
        """
        if getattr(self, slot, None) is None:
            setattr(self, slot, [])
        return getattr(self, slot)

    def _coerce_range(self, domain):
        """Accept None | Range | (lo, hi[, step]) | {lo, hi[, step, enforce]} → Range."""
        if domain is None or isinstance(domain, _dm().Range):
            return domain
        if isinstance(domain, dict):
            kw = {k: v for k, v in domain.items() if k in ("lo", "hi", "step", "enforce") and v is not None}
            for k in ("lo", "hi", "step"):
                if k in kw:
                    kw[k] = float(kw[k])
            return _dm().Range(**kw) if kw else None
        if isinstance(domain, (list, tuple)):
            if len(domain) == 2:
                lo, hi = domain
                return _dm().Range(lo=float(lo), hi=float(hi))
            if len(domain) == 3:
                lo, hi, step = domain
                return _dm().Range(lo=float(lo), hi=float(hi), step=float(step))
        return domain

    def _coerce_equation(self, expr, lhs: str | None = None):
        """Coerce str | sympy.Eq | sympy.Expr | Equation into this record's own Equation.

        Also normalizes common implicit multiplication patterns in string expressions, e.g.:
        - a(Y - X) -> a*(Y - X) when 'a' is not a known function
        - XY -> X*Y, cZ -> c*Z, 2X -> 2*X, X2 -> X*2

        """
        if isinstance(expr, _dm().Equation):
            return expr
        if hasattr(expr, "rhs") and not isinstance(expr, Eq):
            return _dm().Equation(lhs=getattr(expr, "lhs", lhs), rhs=expr.rhs)
        if isinstance(expr, Eq):
            return _dm().Equation(lhs=str(expr.lhs), rhs=str(expr.rhs))
        return _dm().Equation(lhs=lhs, rhs=expr)

    # Parameters
    def add_parameter(
        self,
        name: str,
        value: float | None = None,
        unit: str | None = None,
        description: str | None = None,
        domain=None,
        definition: str | None = None,
        symbol: str | None = None,
    ):
        """Add a parameter to the model.

        Args:
            name: Parameter name (also its dict key).
            value: Numeric default value.
            unit: Physical unit.
            description: Human-readable description.
            domain: Valid range as a `Range`, `(lo, hi[, step])` tuple, or dict.
            definition: Formal definition or ontology reference.
            symbol: Display symbol.

        Returns:
            `self`, to allow fluent chaining.
        """
        rng = self._coerce_range(domain)
        self.parameters[str(name)] = _dm().Parameter(
            name=str(name),
            value=value,
            unit=unit,
            description=description,
            domain=rng,
            definition=definition,
            symbol=symbol,
        )
        return self

    def update_parameters_from_equations(self, default_value: float = 1.0, overwrite: bool = False):
        """Scan all equations and add any free symbols as parameters (default value if missing).

        - Skips symbols that are known state variables, derived variables, or function arguments
        - Skips the time symbol 't'
        - Removes any previously added parameters that later become known entities
        - Returns the list of parameter names that were added (or updated if overwrite=True)
        """
        # Gather equations as sympy Eq objects
        eqs = self.get_equations(format="dict")
        all_eqs = []
        for key in [
            "derived-parameters",
            "functions",
            "derived-variables",
            "state-equations",
            "output-transformations",
        ]:
            all_eqs.extend(eqs.get(key, []) or [])

        # Known non-parameter entities: states, derived vars, output transforms, derived parameters, function arguments, and 't'
        nonparam_known = set(map(str, self.state_variables))
        nonparam_known |= set(map(str, self.derived_variables))
        nonparam_known |= set(map(str, self.output or []))  # output is list of strings
        nonparam_known |= set(map(str, self.derived_parameters))
        for f in self.functions.values():
            nonparam_known |= {str(name) for name in f.arguments}
        nonparam_known.add("t")

        parameters = self.parameters
        # If any existing parameters clash with known entities, remove them (they were falsely inferred earlier)
        to_remove = [pname for pname in list(parameters) if str(pname) in nonparam_known]
        for pname in to_remove:
            del parameters[pname]

        # Known symbols also include existing parameters (after clean-up above)
        known = set(map(str, parameters)) | nonparam_known

        # Collect all free symbols appearing in RHS (and LHS just in case)
        found = set()
        for eq in all_eqs:
            for s in getattr(eq.rhs, "free_symbols", set()):
                found.add(str(s))
            for s in getattr(eq.lhs, "free_symbols", set()):
                found.add(str(s))

        added = []
        for s in sorted(found):
            if s in known:
                continue
            if overwrite or s not in self.parameters:
                self.parameters[s] = _dm().Parameter(name=s, value=float(default_value))
                added.append(s)

        return added

    # (No generic setters/removers; callers can mutate self.parameters[...] if needed)

    # State variables
    def add_state_variable(
        self,
        name: str,
        equation=None,
        *,
        description: str | None = None,
        domain=None,
        boundaries=None,
        initial_value: float | None = 0.1,
        unit: str | None = None,
        coupling_variable: bool = False,
        stimulation_variable: bool | None = None,
        symbol: str | None = None,
    ):
        """Add a state variable (with its differential equation) to the model.

        Any free symbols in `equation` that are not yet known are auto-registered as parameters. A legacy `boundaries` clamp is folded into `domain` (with the descriptive range preserved as the sampling `distribution`).

        Args:
            name: State-variable name (also its dict key).
            equation: RHS of its time-derivative equation; accepts a string,
                `sympy.Eq`/`Expr`, or `Equation`.
            description: Human-readable description.
            domain: Valid/sampling range as a `Range`, tuple, or dict.
            boundaries: Legacy hard-clamp range, folded into `domain`.
            initial_value: Default initial condition.
            unit: Physical unit.
            coupling_variable: Mark this variable as observed for network coupling.
            stimulation_variable: Mark this variable as a stimulation target.
            symbol: Display symbol.

        Returns:
            `self`, to allow fluent chaining.
        """
        eq = self._coerce_equation(equation, lhs=str(name)) if equation is not None else None
        # ``boundaries`` is the legacy name for a hard clamp; fold it into the unified ``domain`` with enforce='clamp'. When both are given, the clamp is the operative domain and the descriptive ``domain`` (the IC-sampling range) is preserved as the sampling ``distribution`` rather than dropped.
        _domain, _distribution = from_ontology._fold_range_boundaries(
            self._coerce_range(domain),
            self._coerce_range(boundaries) if boundaries is not None else None,
        )
        self.state_variables[str(name)] = _dm().StateVariable(
            name=str(name),
            equation=eq,
            description=description,
            domain=_domain,
            distribution=_distribution,
            initial_value=initial_value if initial_value is not None else None,
            unit=unit,
            coupling_variable=coupling_variable,
            stimulation_variable=stimulation_variable,
            symbol=symbol,
        )
        # Automatically infer and add missing parameters referenced in the new equation
        self.update_parameters_from_equations(default_value=1.0, overwrite=False)
        return self

    # (No generic removers; callers can del self.state_variables[name] if needed)

    # Derived variables
    def add_derived_variable(
        self,
        name: str,
        expression=None,
        *,
        conditionals: list[tuple[object, object]] | None = None,
        unit: str | None = None,
        description: str | None = None,
        symbol: str | None = None,
    ):
        """Add a derived (algebraic) variable to the model.

        Args:
            name: Derived-variable name (also its dict key).
            expression: RHS expression; accepts a string, `sympy.Eq`/`Expr`, or `Equation`.
            conditionals: Optional list of `(expression, condition)` pairs defining a piecewise/conditional variable.
            unit: Physical unit.
            description: Human-readable description.
            symbol: Display symbol.

        Returns:
            `self`, to allow fluent chaining.
        """
        eq = self._coerce_equation(expression, lhs=str(name)) if expression is not None else _dm().Equation(lhs=str(name))
        if conditionals:
            eq.conditionals = [
                _dm().ConditionalBlock(condition=str(cond), expression=str(expr)) for expr, cond in conditionals
            ]
        self.derived_variables[str(name)] = _dm().DerivedVariable(
            name=str(name),
            equation=eq,
            unit=unit,
            description=description,
            symbol=symbol,
        )
        return self

    # (No generic removers; callers can del self.derived_variables[name] if needed)

    # Functions
    def add_function(
        self,
        name: str,
        expression=None,
        *,
        arguments=(),
        description: str | None = None,
        definition: str | None = None,
    ):
        """Add a reusable function definition to the model.

        Args:
            name: Function name (also its dict key).
            expression: Function body; accepts a string, `sympy.Eq`/`Expr`, or `Equation`.
            arguments: Argument names as a sequence, or a mapping of name to
                `Parameter`.
            description: Human-readable description.
            definition: Formal definition or ontology reference.

        Returns:
            `self`, to allow fluent chaining.
        """
        # Normalize arguments into a dict[str, Parameter]
        if isinstance(arguments, dict):
            args_dict = {
                str(k): (v if isinstance(v, _dm().Parameter) else _dm().Parameter(name=str(k))) for k, v in arguments.items()
            }
        else:
            args = list(arguments) if isinstance(arguments, (list, tuple)) else []
            args_dict = {str(a): _dm().Parameter(name=str(a)) for a in args}
        eq = self._coerce_equation(expression, lhs=str(name)) if expression is not None else None
        self.functions[str(name)] = _dm().Function(
            name=str(name),
            equation=eq,
            arguments=args_dict,
            description=description,
            definition=definition,
        )
        return self

    # Coupling and Output transforms
    def add_coupling_input(
        self,
        name: str,
        description: str | None = None,
        unit: str | None = None,
        dimension: int = 1,
        keys: list[str] | None = None,
    ):
        """Add a coupling input (a network-supplied term) to the model.

        Any existing parameter with the same name is removed so the name resolves to the coupling input.

        Args:
            name: Coupling-input name (also its dict key).
            description: Human-readable description.
            unit: Accepted for backward compatibility; not currently stored on the coupling input.
            dimension: Number of components the input carries.
            keys: Optional sub-keys addressed by the coupling input.

        Returns:
            `self`, to allow fluent chaining.
        """
        key = str(name)
        self.coupling_inputs[key] = _dm().CouplingInput(
            name=key,
            description=description,
            dimension=dimension,
            keys=keys or [],
        )
        # Keep parameters clean: remove any parameter with same name
        parameters = self.parameters
        if key in parameters:
            del parameters[key]

        return self

    def add_output(
        self,
        name: str,
        expression=None,
        *,
        unit: str | None = None,
        description: str | None = None,
    ):
        """Add an output variable. Creates a derived_variable and adds its name to output list."""
        name_str = str(name)
        # Create derived variable with the equation
        eq = self._coerce_equation(expression, lhs=name_str) if expression is not None else None
        self.derived_variables[name_str] = _dm().DerivedVariable(
            name=name_str, equation=eq, unit=unit, description=description
        )
        # Add reference to output list
        output = self._sequence("output")
        if name_str not in output:
            output.append(name_str)
        return self

    # Derived parameters
    def add_derived_parameter(
        self,
        name: str,
        expression=None,
        *,
        unit: str | None = None,
        description: str | None = None,
        symbol: str | None = None,
    ):
        """Add a derived parameter (computed from other parameters) to the model.

        Args:
            name: Derived-parameter name (also its dict key).
            expression: RHS expression; accepts a string, `sympy.Eq`/`Expr`, or `Equation`.
            unit: Physical unit.
            description: Human-readable description.
            symbol: Display symbol.

        Returns:
            `self`, to allow fluent chaining.
        """
        eq = self._coerce_equation(expression, lhs=str(name)) if expression is not None else None
        self.derived_parameters[str(name)] = _dm().DerivedParameter(
            name=str(name),
            equation=eq,
            unit=unit,
            description=description,
            symbol=symbol,
        )
        return self

    def plot_ontology(self, **kwargs):
        """Plot this model's ontology graph.

        Args:
            **kwargs: Forwarded to `tvbo.report.plot.ontology.plot_model`.

        Returns:
            The rendered ontology plot.
        """
        from tvbo.report.plot import ontology

        return ontology.plot_model(self.ontology, **kwargs)

    def plot(self, *dims, **kwargs):
        """Plot trajectories of this dynamics in 1D, 2D, or 3D.

        See :func:`tvbo.report.plot.dynamics.plot_dynamics` for parameters.
        """
        from tvbo.report.plot.dynamics import plot_dynamics
        from tvbo.report.plot.dynamics_layout import plot_dynamics_layout

        layout = kwargs.pop("layout", None)
        panels = kwargs.pop("panels", None)
        if layout is not None or panels is not None:
            return plot_dynamics_layout(
                self,
                layout=layout,
                panels=panels,
                figsize=kwargs.pop("figsize", None),
                subplot_kwargs=kwargs.pop("subplot_kwargs", None),
                fig=kwargs.pop("fig", None),
                axes=kwargs.pop("axes", None),
            )

        return plot_dynamics(self, *dims, **kwargs)

    def animate(self, parameter, values, *dims, **kwargs):
        """Animate by sweeping one parameter through ``values``.

        See :func:`tvbo.report.plot.dynamics.animate_dynamics` for parameters.
        Returns a :class:`matplotlib.animation.FuncAnimation`.
        """
        from tvbo.report.plot.dynamics import animate_dynamics

        return animate_dynamics(self, parameter, values, *dims, **kwargs)

    def symbolic_rhs(self, obj, evaluate: bool = True):
        """The parsed right-hand side of one of this model's elements.

        Resolved through the symbolic layer, so rendering an element reuses the expression already parsed for it rather than parsing its metadata again — the reason a second `render` on the same model costs nothing. Falls back to the element's own `Equation` for anything the model does not declare (a stimulus, a caller's ad-hoc element); `parse_eq` accepts either, so the caller does not need to know which.

        *evaluate* must match what the caller would have parsed with. A backend that preserves authored term order needs the unevaluated form: SymPy canonicalises `a + V*b + c*V**2` out of the order its author wrote it in, and the emitted source is compared against a frozen reference.
        """
        name = str(obj.name) if getattr(obj, "name", None) else ""
        if name:
            for group in self._symbolic_form(evaluate=evaluate).values():
                if name in group:
                    return group[name].rhs
        return obj.equation

    def render_equation(self, obj, format="latex", inline_functions=False, **kwargs):
        """Render a model element's equation to a string.

        Handles conditional derived variables (converting `conditionals` to a SymPy `Piecewise`) and can optionally inline the model's function definitions.

        Args:
            obj: A model element exposing an `equation` (state/derived variable, derived parameter, …).
            format: Output format, e.g. `"latex"`, `"numpy"`, `"julia"`.
            inline_functions: If `True`, substitute model function bodies inline instead of emitting function calls.
            **kwargs: Forwarded to `tvbo.generate.printing.code.render_equation`.

        Returns:
            The rendered equation in the requested format.
        """
        from tvbo.generate.printing.code import render_equation

        scope = self.get_symbolic_elements()
        # Tell the printer which names are functions so it emits f(x) cleanly
        uf = {str(name): str(name) for name in self.functions}

        inline_funcs = expression.function_bodies(self) if inline_functions else None
        if inline_funcs:
            # Inlined calls leave no function heads for the printer to name
            uf = {}

        return render_equation(
            self.symbolic_rhs(obj, evaluate=not kwargs.get("preserve_order", False)),
            local_dict=scope,
            format=format,
            user_functions=uf,
            inline_funcs=inline_funcs,
            **kwargs,
        )

    def render_equation_cse(self, obj, format="numpy", inline_functions=False, **kwargs):
        """Common-subexpression-eliminated variant of :meth:`render_equation`.

        Returns ``(setup, final)`` — a list of ``(name, expr)`` assignments plus the return expression — so interpreted backends (TVB / numpy) evaluate each shared subexpression (notably repeated model-function calls) once instead of per occurrence. Builds the same symbolic scope / user-function set as :meth:`render_equation`; see :func:`tvbo.generate.printing.code.render_equation_cse`.
        """
        from tvbo.generate.printing.code import render_equation_cse

        scope = self.get_symbolic_elements()
        uf = {str(name): str(name) for name in self.functions}

        inline_funcs = expression.function_bodies(self) if inline_functions else None
        if inline_funcs:
            uf = {}

        return render_equation_cse(
            self.symbolic_rhs(obj, evaluate=not kwargs.get("preserve_order", False)),
            local_dict=scope,
            format=format,
            user_functions=uf,
            inline_funcs=inline_funcs,
            **kwargs,
        )

    def fill_in_equations(self, **kwargs):
        """Substitute parameter values (and any overrides) into every equation.

        Parameter symbols are replaced with their numeric values, then any `**kwargs` overrides are applied, and finally all coupling inputs are forced to `0` (for fixed-point / equilibrium analysis) — so a `kwargs` entry named after a coupling input is overridden by that `0`.

        Args:
            **kwargs: Additional symbol-name to value substitutions.

        Returns:
            The list of equations with substitutions applied.
        """
        # Substitute parameters and defaults into equations (useful for fixed-point search)
        sub = self.keyed_parameters
        sub.update(kwargs)
        # Set all coupling inputs to 0 for fixed-point analysis
        for ci in self.coupling_inputs.keys():
            sub[ci] = 0
        sub = mathematical_values(sub)
        return [eq.subs(sub) for eq in self.get_equations().values()]

    def get_dependency_tree(self, ontomapping=False, include_state_equations=False, through_functions=False):
        """Build the equation dependency graph for this model.

        Nodes are the model's symbols; each edge points from a dependency to the quantity whose equation uses it (dependencies → dependents). State equations are excluded by default to avoid cycles in discrete systems.

        Args:
            ontomapping: If `True`, also build an ontology-class version of the graph and the symbol↔ontology-class mappings.
            include_state_equations: If `True`, include state equations in the graph.
            through_functions: If `True`, each function of the model is one node between what its calls are given and the equations that call it; otherwise a call counts as the symbols of its arguments.

        Returns:
            The dependency graph, or — when `ontomapping` is `True` — the tuple `(graph, ontology_graph, symbol_to_onto, onto_to_symbol)`.
        """
        import sympy

        # State equations are excluded by default: in a discrete system an algebraic derived variable and the states read each other within one step, which is a cycle.
        eqs = self.get_equations(format="dict")
        eq_list = []
        for key in ["derived-parameters", "functions", "derived-variables"]:
            eq_list.extend(eqs.get(key, []))
        if include_state_equations:
            eq_list.extend(eqs.get("state-equations", []))

        G = dependencies.dependency_tree(eq_list, through_functions=through_functions)

        if not ontomapping:
            return G

        symbol_onto_mapping = {}
        onto_symbol_mapping = {}
        # Coupling inputs don't have model-specific suffixes in ontology
        coupling_term_names = set(self.coupling_inputs.keys())
        for n in G.nodes:
            suffix = ontology.get_model_suffix(self.ontology or self.name) if str(n) not in coupling_term_names else ""
            if isinstance(n, sympy.core.function.Derivative):
                searchstr = f"{n.args[0]}dot{suffix}"
            else:
                searchstr = f"{n}{suffix}"
            search = ontology.intersection(
                ontology.onto.search(label=searchstr),
                ontology.onto[self.name].descendants(),
            )
            if len(search) == 1:
                ontoclass = search[0]
                symbol_onto_mapping[n] = ontoclass

        for s, onto_cls in symbol_onto_mapping.items():
            onto_symbol_mapping[onto_cls] = s

        G_onto = nx.MultiDiGraph()
        for n in G.nodes():
            if n in symbol_onto_mapping:
                G_onto.add_node(symbol_onto_mapping[n])
        for u, v in G.edges():
            if u in symbol_onto_mapping and v in symbol_onto_mapping:
                G_onto.add_edge(symbol_onto_mapping[u], symbol_onto_mapping[v])

        return G, G_onto, symbol_onto_mapping, onto_symbol_mapping

    def plot_dependency_tree(
        self,
        ax=None,
        edgecolor="#426665",
        color_nodes_by=None,
        pos="graphviz",
        edgekwargs=None,
        style="tree",
        **kwargs,
    ):
        """Plot the model's equation dependency graph.

        Args:
            ax: Existing matplotlib axis to draw into; if omitted, a new figure is created and returned.
            edgecolor: Node edge color.
            color_nodes_by: Ontology attribute used to color nodes by category.
            pos: Node layout, `"graphviz"` (hierarchical) or otherwise a
                Kamada–Kawai layout.
            edgekwargs: Extra keyword arguments for edge drawing.
            style: `"tree"` puts every symbol above the derivatives it enters. `"graph"` merges each derivative with its state, draws the variables in boxes with an arrow per dependency, which shows the feedback between them, and sets the parameters and inputs small beside what they enter; the arguments above except `ax` belong to the tree and do not apply.
            **kwargs: Forwarded to the node-drawing helper, or for `"graph"` to [`plot_equation_graph`](../plot/equation_graph.qmd#plot_equation_graph) (`places`, `colors`, `names`, `filled`), with `coupling`, a network's coupling functions by the input they fill, to draw what such an input is made of.

        Returns:
            The created figure when `ax` was not supplied, otherwise `None`.

        Raises:
            ValueError: If `style` is neither, or if the axes given are too small for the graph.
        """
        import sympy

        from tvbo.report.plot import ontology as ontology_plot

        if style == "graph":
            from tvbo.report.plot.equation_graph import plot_equation_graph

            return plot_equation_graph(self, ax=ax, **kwargs)
        if style != "tree":
            raise ValueError(f"style must be 'tree' or 'graph', not {style!r}")

        if not ax:
            fig, ax = plt.subplots(figsize=(12, 2))
            return_fig = True
        else:
            return_fig = False

        G = self.get_dependency_tree(include_state_equations=True, through_functions=True)
        if isinstance(G, tuple):
            G = G[0]

        if color_nodes_by is not None:
            G, G_onto, symbol_onto_mapping, onto_symbol_mapping = self.get_dependency_tree(
                ontomapping=True, include_state_equations=True, through_functions=True
            )
            edgecolor = None
            cat_dict, categories = ontology_plot.get_node_color_mapping(G_onto, color_nodes_by, return_categories=True)
            kwargs.update({"node_colors": [cat_dict[categories[symbol_onto_mapping[n]]] for n in G.nodes]})

        G = nx.relabel_nodes(
            G,
            {
                Symbol("local_coupling"): Symbol("c_loc"),
                Symbol("c_pop0"): Symbol("c_glob"),
            },
        )

        if pos == "graphviz":
            pos = nx.nx_pydot.graphviz_layout(G, prog="dot")

            min_y = min(
                (y for key, (x, y) in pos.items() if isinstance(key, sympy.Derivative)),
                default=None,
            )
            if min_y is not None:
                pos = {key: (x, min_y) if isinstance(key, sympy.Derivative) else (x, y) for key, (x, y) in pos.items()}
        else:
            pos = nx.kamada_kawai_layout(G)

        ontology_plot.draw_custom_nodes(
            G,
            pos,
            labels={node: f"${sympy.latex(node)}$" for node in G.nodes},
            ax=ax,
            alpha=1,
            facecolor="white",
            edgecolor=edgecolor,
            **kwargs,
        )

        edgekwargs = edgekwargs if edgekwargs is not None else {"connectionstyle": "arc3,rad=0", "edge_color": "grey"}
        edges = nx.draw_networkx_edges(G, pos, ax=ax, width=0.5, **edgekwargs)
        for e in edges:
            e.set_zorder(0)
        ax.axis("off")
        ax.set_xlim([1.01 * lim for lim in ax.get_xlim()])

        if return_fig:
            for ax in fig.axes:
                ax.set_box_aspect(1)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

            fig.tight_layout()

            plt.close()
            return fig

    def execute(self, format="tvb", **kwargs):
        """Generate and execute the model code, returning a runnable object.

        Dispatches on `format`: builds a configured TVB model instance, a tvboptim dynamics instance, or a plain dfun callable.

        Args:
            format: Backend to execute, e.g. `"tvb"`, `"tvboptim"`, or a code format yielding a dfun.
            **kwargs: Constructor/runtime arguments forwarded to the executed code.

        Returns:
            The executed object, whose type depends on `format`.

        Raises:
            ValueError: If `format` declares no entry point, so nothing can be re-entered from the rendered source.
        """
        from tvbo.generate.parts import part_format
        from tvbo.run.runtimes.python import bound

        key, _ = part_format("Dynamics", format)
        if key not in ("tvb", "tvboptim"):
            return bound(self, format, **kwargs)
        built = bound(self, format)(**kwargs)
        if key == "tvb":
            built.title = self.label
            built.configure()
        return built

    def get_initial_values(self, default=0.1, random=False, N=1, seed=0, **kwargs):
        """Build the initial state vector for a simulation.

        If any state variable defines a `distribution` (or `random=True`), initial values are sampled from it, by the family, spread and bounds `initial_state_distribution` gives every backend that draws an initial state; otherwise each variable's `initial_value` (or `default`) is used.

        Args:
            default: Fallback value for variables without an initial value.
            random: Deprecated flag to sample from each variable's domain.
            N: Number of samples per state variable.
            seed: The run's seed (`run_seed`). A distribution draws from its own `seed` where it declares one, else from this one (`initial_state_distribution`), on a generator keyed also by the variable's position among the variables that declare a distribution, as tvboptim folds that position into its key, so two variables under one seed draw independently. A draw scales and shifts the generator's standard variate in two roundings, which give the same bits on every platform, where numpy's own `uniform` and `normal` fuse them into one on arm64.
            **kwargs: Ignored extra arguments.

        Returns:
            A NumPy array of initial values. When sampling from a distribution (or `random=True`) the shape is `(n_state_variables, N)`; otherwise it is 1-D with one entry per state variable.
        """
        from tvbo.specify.elaboration.distributions import initial_state_distribution

        if random:
            import warnings

            warnings.warn(
                "random=True is deprecated. Set distribution on state variables instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        # Auto-detect: if any SV has a distribution, sample from it
        has_distributions = any(getattr(sv, "distribution", None) for sv in self.state_variables.values())
        if random or has_distributions:
            init = []
            drawn = 0
            for sv in self.state_variables.values():
                dist = getattr(sv, "distribution", None)
                if dist:
                    spec = initial_state_distribution(sv, seed)
                    rng = np.random.default_rng((spec["seed"], drawn))
                    drawn += 1
                    if spec["family"] == "normal":
                        sv_init = spec["loc"] + spec["scale"] * rng.standard_normal(N)
                    else:
                        sv_init = spec["lo"] + (spec["hi"] - spec["lo"]) * rng.random(N)
                elif random:
                    # Legacy fallback: sample from the domain range. The domain may carry a one-sided clamp (e.g. [0, inf) for a firing rate), so guard against non-finite / inverted bounds — uniform(0, inf) would yield inf/NaN initial states.
                    dlo = getattr(sv.domain, "lo", None) if sv.domain else None
                    dhi = getattr(sv.domain, "hi", None) if sv.domain else None
                    lo = dlo if (isinstance(dlo, (int, float)) and np.isfinite(dlo)) else -10.0
                    hi = dhi if (isinstance(dhi, (int, float)) and np.isfinite(dhi)) else 10.0
                    if hi <= lo:
                        hi = lo + 1.0
                    sv_init = np.random.uniform(lo, hi, size=N)
                else:
                    # No distribution, no random flag → use initial_value
                    sv_init = np.repeat(values.initial_value(sv, default), N)
                init.append(sv_init)
        else:
            init = [values.initial_value(sv, default) for sv in self.state_variables.values()]
        return np.array(init)

    def run(self, format="python", **options) -> data_types.TimeSeries | BifurcationResult:
        """Run the model by itself on a backend: its course, or its branch where the backend continues equilibria (`tvbo.run.experiment.run_model`).

        Args:
            format: The backend, by its key or an alias. ``"python"`` is tvbo's own integrator.
            **options: ``duration`` and ``dt``, by default the schema's; ``continuation``, the `Continuation` a continuation backend runs; for ``"python"`` also ``integration``, the `Integrator` whose method the run steps by, the times ``t`` in place of ``duration`` and ``dt``, the opening state ``u_0`` and the arguments of the model's derivative function, such as ``stimulus``; and any option of the backend.

        Returns:
            A [`TimeSeries`](#tvbo.run.results.types.TimeSeries), or a `BifurcationResult` from a continuation backend.
        """
        from tvbo.run.experiment import run_model

        return run_model(self, format, **options)

    def add_stimulus(self, stimulus, as_derived_variable=True):
        """Attach a stimulus to the model.

        Warns if no state variable is marked as a stimulation target.
        Depending on `as_derived_variable`, the stimulus is either stored on `self.stimulus` or lowered into a `stim_t` derived variable plus suffixed stimulus parameters.

        Args:
            stimulus: A
                [`Stimulus`](#tvbo.specify.datamodel.Stimulus) to apply.
            as_derived_variable: If `True`, inline the stimulus as a `stim_t` derived variable; if `False`, store the `Stimulus` object directly.
        """
        if not any([sv.stimulation_variable for sv in self.state_variables.values()]) and not any(
            ["stim_t" in sv.equation.rhs for sv in self.state_variables.values()]
        ):
            import warnings

            warnings.warn(
                "No state variable with attribute `stimulation_variable=True` set. Stimulation will have no effect.",
                stacklevel=2,
            )
        if isinstance(stimulus, datamodel.Stimulus) and not as_derived_variable:
            self.stimulus = stimulus

        elif stimulus.equation is not None and as_derived_variable:
            eq, params = stimulus.get_expression()
            param_map = {k: Symbol(str(k) + "_stim") for k in params.keys()}
            params = {param_map[k]: v for k, v in params.items()}
            eq = eq.subs(param_map)
            self.derived_variables.update({"stim_t": _dm().DerivedVariable(name="stim_t", equation=_dm().Equation(rhs=eq))})
            self.parameters.update({str(k): _dm().Parameter(name=str(k), value=v) for k, v in params.items()})

    def parameter_table(self):
        """Return a pandas DataFrame of the model's parameters.

        Returns:
            A DataFrame with `Parameter`, `Value`, and `Description` columns.
        """
        import pandas as pd

        df = pd.DataFrame(
            [
                {
                    "Parameter": p.name,
                    "Value": p.value,
                    "Description": p.description,
                }
                for p in self.parameters.values()
            ]
        )
        return df
