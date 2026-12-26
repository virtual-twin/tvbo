"""Ontology-backed metadata, code generation and factories for :class:`Integrator`.

Attached to the generated classes by name (``IntegratorMethods`` -> ``Integrator``).
Only schema fields are ever stored; everything derived from the ontology is a property, so an integrator can be serialized at any point without carrying runtime state.

Population from the ontology is NOT done at construction. It is :meth:`IntegratorMethods.enrich`, called explicitly and idempotent, so that resolving an integrator against the ontology stays an act the caller asks for rather than the cost of naming one. The wrapper this replaces called it from ``__init__``, which meant it ran for a directly constructed integrator and not for a loaded one; the loaded path compensated with its own call, and that call is now the only one.

A mixin *can* hook construction — see :mod:`tvbo.specify.methods` on validators and ``model_post_init``. This one deliberately does not.
"""

from __future__ import annotations

from functools import cache

from tvbo.specify.methods._runtime import Catalogued


@cache
def _ontology_schemes() -> frozenset[tuple]:
    """The scheme (`IntegratorMethods._scheme`) the ontology holds for each method tvbo knows, one of no expression for an adaptive solver among them."""
    from tvbo.explore.ontology.owl import get_integrator
    from tvbo.generate.printing.templater import get_integrator_info
    from tvbo.specify.elaboration.integration import INTEGRATION_METHODS

    known = [get_integrator_info(found) for found in map(get_integrator, INTEGRATION_METHODS) if found]
    return frozenset((tuple(info["intermediate_steps"]), info["dX_expr"]) for info in known)


class IntegratorMethods(Catalogued):
    """Ontology metadata, rendering and loading for an integrator."""

    @property
    def metadata(self):
        """The integrator itself, exposed for backward compatibility."""
        return self

    @property
    def ontoclass(self):
        """The ontology class for this integrator, resolved from `method`.

        Resolves a string `method` via the ontology, passes through an existing ontology `ThingClass`, and yields `None` otherwise. The spelling is canonicalised first, so the ontology is asked under the one name its label carries however the recipe wrote it, and a spelling tvbo has no symbolic form for yields `None` rather than raising — `Integrator.method` is an open vocabulary for a backend that supplies its own solver, and this property is asked at construction, where a Julia recipe naming `AutoTsit5` must still load.
        """
        import owlready2

        from tvbo.explore.ontology import owl as ontology
        from tvbo.specify.elaboration.integration import integration_method

        if not isinstance(getattr(self, "method", None), str):
            return self.method if isinstance(self.method, owlready2.entity.ThingClass) else None
        canonical = integration_method(self.method, strict=False)
        return ontology.get_integrator(canonical) if canonical else None

    @property
    def info(self):
        """The code-generation metadata dict for this integrator's ontology class."""
        from tvbo.generate.printing import templater

        return templater.get_integrator_info(self.ontoclass)

    @property
    def class_name(self):
        """The generated integrator class name, suffixed with `Stochastic` when noisy."""
        base = self.info.get("class_name", "Integrator")
        return base + ("Stochastic" if self.stochastic else "")

    @property
    def stochastic(self):
        """Whether the integrator is stochastic, i.e. has a noise component."""
        return bool(getattr(self, "noise", None))

    @property
    def noise_wrapper(self):
        """The noise, or `None` when non-stochastic: a `Noise` carries its computed properties and code-generation helpers itself."""
        return self.noise if self.stochastic else None

    @property
    def current_step(self):
        """The current integration step, a stateless default of `0`."""
        return 0

    def _scheme(self) -> tuple:
        """``(stages, update)``: the right-hand sides of the intermediate expressions, in their order, and of the update expression, ``None`` where there is none."""
        update = getattr(getattr(self, "update_expression", None), "equation", None)
        stages = tuple(str(stage.equation.rhs) for stage in (self.intermediate_expressions or {}).values())
        return stages, None if getattr(update, "rhs", None) is None else str(update.rhs)

    def states_own_scheme(self) -> bool:
        """Whether this integrator writes out an update expression of its own, and not the scheme `enrich` fills in for a method the ontology knows."""
        scheme = self._scheme()
        return scheme[1] is not None and scheme not in _ontology_schemes()

    def enrich(self, source: str | None = None):
        """Fill the ontology-derived fields that are still unset, and those that hold the scheme of another method the ontology knows, which `method` named when they were filled. Idempotent.

        The same verb as :meth:`IriEnrichable.enrich`, and the same gap-filling contract, but its own implementation and no *key*: an integrator names an ontology method rather than a curated entity, so there is nothing for the database to answer and nothing to redirect the lookup at.
        """
        from tvbo.explore.ontology.owl import onto
        from tvbo.specify.datamodel import DerivedVariable, Equation

        if source not in (None, "ontology"):
            raise ValueError(f"Integrator has no {source!r} to enrich from.")

        oc = self.ontoclass
        if not oc:
            return self
        info = self.info
        try:
            if hasattr(self, "scipy_ode_base"):
                self.scipy_ode_base = onto.SciPyODEBase in oc.is_a
        except Exception:
            pass

        if self._scheme() in _ontology_schemes() - {(tuple(info["intermediate_steps"]), info["dX_expr"])}:
            self.intermediate_expressions, self.update_expression, self.number_of_stages = {}, None, None

        if getattr(self, "intermediate_expressions", None) in (None, {}):
            steps = info.get("intermediate_steps", [])
            if steps:
                for i, eq in enumerate(steps):
                    self.intermediate_expressions[f"X{i + 1}"] = DerivedVariable(
                        name=f"X{i + 1}", equation=Equation(lhs=f"X{i + 1}", rhs=eq)
                    )
        if getattr(self, "number_of_stages", None) in (None, 0) and "n_dx" in info:
            self.number_of_stages = info["n_dx"]
        else:
            self.number_of_stages = len(self.intermediate_expressions) + 1

        if getattr(self, "update_expression", None) is None and "dX_expr" in info:
            self.update_expression = DerivedVariable(name="dX", equation=Equation(lhs="X_{t+1}", rhs=info["dX_expr"]))
        return self

    def stage_times(self) -> dict[str, float]:
        """When each intermediate state of the scheme stands, in steps after the start of the step: ``X + dt/2 * dX1`` half a step in. It is the state a field of one everywhere would reach from zero, which is how a scheme's weights place its stages."""
        from sympy import Symbol

        from tvbo.specify.equations.expression import parse_eq

        at = {Symbol("X"): 0, Symbol("noise"): 0, Symbol("stimulus"): 0, Symbol("dt"): 1, Symbol("dX0"): 1}
        at.update({Symbol(f"d{name}"): 1 for name in self.intermediate_expressions})
        times = {}
        for name, stage in self.intermediate_expressions.items():
            times[name] = at[Symbol(name)] = float(parse_eq(stage.equation).subs(at))
        return times

    def render_code(self, format="tvb", **kwargs):
        """Render the integrator as source code for the requested backend.

        Args:
            format:
                Target backend; `"tvb"` selects the TVB template, while `"autodiff"` or
                `"jax"` selects the JAX template.
            **kwargs:
                Extra values forwarded to the JAX template render context.

        Returns:
            The rendered source code as a string.

        Raises:
            ValueError: If `format` is not a recognized backend.
        """
        from tvbo.generate import templates
        from tvbo.generate.formats import refuse_code_in_record

        refuse_code_in_record(self, format)
        if format == "tvb":
            template = templates.lookup.get_template("tvbo-tvb-integration.py.mako")
            return template.render(integrator=self)
        if format.lower() in ["autodiff", "jax"]:
            template = templates.lookup.get_template("tvbo-jax-integrate.py.mako")
            return template.render(integration=self, **kwargs)
        raise ValueError(f"Unknown format: {format}")

    def execute(self, format="tvb"):
        """Render, execute, and instantiate the integrator backend object.

        For the `tvb` backend the integrator class is instantiated, wiring in an executed noise object when stochastic; for other backends the generated class is returned.

        Args:
            format:
                Target backend passed through to code generation.

        Returns:
            The executed backend integrator object or class.
        """
        from tvbo.generate.printing import templater

        local_vars = {}
        exec(self.render_code(format=format), templater.exec_globals, local_vars)

        if format.lower() != "tvb":
            return local_vars[self.class_name]
        params = {}
        if self.stochastic and self.noise_wrapper is not None:
            params["noise"] = self.noise_wrapper.execute()
        return local_vars[self.class_name](**params)
