"""Ontology population, symbolic reading, code generation and plotting for coupling.

Attached to the generated classes by name (``CouplingMethods`` -> ``Coupling``), so a coupling carries these however it was built. The experiment loader used to reassign ``__class__`` to reach the one nested in a loaded experiment, which left couplings reached any other way — ``network.coupling`` entries, an inner coupling, a hand-built one — as plain records.

A coupling named solely by ``iri`` is expanded before validation, by the dialect; filling one that names its function any other way is :meth:`IriEnrichable.enrich`, whose ontology source is :meth:`CouplingMethods._from_ontology` below.
"""

from __future__ import annotations

import numpy as np

from tvbo.specify.methods._runtime import Catalogued, _dm


def event_parameters(experiment) -> set[str]:
    """The parameter names the events on *experiment*'s edges read or set, each one's ``condition_parameters`` and ``affect_parameters``.

    An event is on the edges when it is declared in a listed edge's own ``events``, or declared on the experiment or in a node's own ``events`` with a ``target_component`` of ``all_edges``, ``edge_<n>`` for ``n`` from 1 to the number of listed edges, or the label of a listed edge, the components whose parameters are the coupling's. One targeting anything else, ``edge_0`` and an ``edge_<n>`` past the last listed edge included, names parameters of the dynamics or of the event itself, so it reads no coupling parameter. The grammar names the component and not the coupling, so on a network with several couplings an edge event's names count for each.
    """
    from tvbo.specify.elaboration.connections import edge_index
    from tvbo.specify.records import keyed_items

    network = getattr(experiment, "network", None)
    edges = getattr(network, "edges", None) or []
    nodes = getattr(network, "nodes", None) or []

    def on_edges(event) -> bool:
        target = event.target_component or ""
        k = edge_index(target, edges)
        return target == "all_edges" or (k is not None and 0 <= k < len(edges))

    targeting = [
        *keyed_items(getattr(experiment, "events", None), "events"),
        *(item for node in nodes for item in keyed_items(node.events, "events")),
    ]
    declared = [event for _, event in targeting if on_edges(event)]
    declared += [event for edge in edges for _, event in keyed_items(edge.events, "events")]
    return {
        str(name) for event in declared for name in [*(event.condition_parameters or []), *(event.affect_parameters or [])]
    }


def _texts(equation) -> list:
    """The right-hand side of *equation* and each branch's condition and expression, none for no equation."""
    if equation is None:
        return []
    branches = equation.conditionals or []
    return [equation.rhs, *(part for branch in branches for part in (branch.condition, branch.expression))]


def fill_network_couplings(experiment) -> dict:
    """*experiment*'s network couplings keyed by the role each plays, each with its default post-expression where it declares none and refused when a parameter is read by none of its expressions and no event on the network's edges (`Coupling.fill_post_expression`, `Coupling.refuse_unread`); the experiment's own couplings are left as they are."""
    from tvbo.specify.elaboration.connections import network_couplings

    read_by_events = event_parameters(experiment)
    couplings = network_couplings(getattr(experiment, "network", None))
    return {key: coupling.fill_post_expression().refuse_unread(read_by_events) for key, coupling in couplings.items()}


class CouplingMethods(Catalogued):
    """Population, rendering and symbolic reading for a coupling function."""

    def _from_ontology(self, key: str) -> bool:
        """Gap-fill from the ontology coupling function *key* labels. True when found."""
        from tvbo.explore.ontology import query
        from tvbo.specify.sources.ontology import coupling_class2metadata

        try:
            hits = query.label_search(key, root_class="Coupling")
        except Exception:
            return False
        if not hits:
            return False
        coupling_class2metadata(hits[0], self, overwrite=False)
        return True

    @classmethod
    def from_ontology(cls, ontoclass):
        """Create a Coupling instance from an ontology Coupling class or name.

        Accepts an owlready2 class, a plain name (``"SigmoidalJansenRit"``), or a CURIE (``"tvbo:SigmoidalJansenRit"``).
        Tries the database YAML first, then falls back to ontology lookup.
        """
        import owlready2

        from tvbo.explore.database import local_name
        from tvbo.explore.ontology import query
        from tvbo.specify.sources.ontology import coupling_class2metadata

        if isinstance(ontoclass, str):
            lookup = local_name(ontoclass)
            coup = cls(name=lookup)
            if coup._from_database(lookup):
                return coup
            hits = query.label_search(lookup, root_class="Coupling", exact_match=["label"])
            if not hits:
                raise ValueError(f"Coupling '{lookup}' not found in database or ontology.")
            ontoclass = hits[0]
        if not isinstance(ontoclass, owlready2.entity.ThingClass):
            raise ValueError("ontoclass must be a string or an ontology Coupling class.")
        coupling = cls(name=ontoclass.label.first())
        coupling_class2metadata(ontoclass, coupling, overwrite=True)
        return coupling

    @property
    def metadata(self):
        """The coupling's own metadata, i.e. this object itself (back-compat accessor)."""
        return self

    def render(self, format="yaml", **kwargs) -> str:
        """Render this coupling in the requested output format.

        Dispatches to `to_yaml`, `report`, or `render_code` depending on `format`.

        Args:
            format: Output format. `"yaml"` serializes to YAML; `"report"`, `"markdown"`, `"md"`, or `"pdf"` produce a human-readable report; any other value is forwarded to `render_code` to generate backend code.
            **kwargs: Forwarded to the underlying renderer (e.g. `filepath`).

        Returns:
            The rendered output as a string.
        """
        fmt = format.lower()
        if fmt == "yaml":
            return self.to_yaml(filepath=kwargs.get("filepath"))
        if fmt in ("report", "markdown", "md", "pdf"):
            report_fmt = "pdf" if fmt == "pdf" else "markdown"
            return self.report(format=report_fmt, **kwargs)
        return self.render_code(format=format, **kwargs)

    def render_code(self, format="tvb", model=None, alt_label=None, **kwargs):
        """Generate backend-specific code for this coupling.

        Args:
            format: Target backend (case-insensitive). One of `"tvb"`, `"autodiff"`/`"jax"`, `"tvboptim"`/`"tvb-optim"`, or `"python"`.
            model: The dynamics the coupling acts on, which the TVB and JAX templates read its gathered states from.
            alt_label: Alternative label accepted for signature compatibility; not used directly by this method.
            **kwargs: Additional arguments forwarded to the selected template.

        Returns:
            The formatted, backend-specific source code as a string.

        Raises:
            ValueError: If `format` is not a supported backend.
        """
        from tvbo.generate import templates
        from tvbo.generate.formats import refuse_code_in_record
        from tvbo.generate.printing import templater

        refuse_code_in_record(self, format)
        coupling = self.fill_post_expression()
        fmt = format.lower()
        if fmt == "tvb":
            rendered_code = templates.lookup.get_template("tvbo-tvb-coupling.py.mako").render(coupling=coupling, model=model)

        elif fmt in ("autodiff", "jax"):
            template = templates.lookup.get_template("tvbo-jax-coupling.py.mako")
            rendered_code = template.render(coupling=coupling, model=model, **kwargs)

        elif fmt in ("tvboptim", "tvb-optim"):
            template = templates.lookup.get_template("tvbo-tvboptim-coupling.py.mako")
            rendered_code = template.render(coupling=coupling, **kwargs)

        elif fmt == "python":
            from tvbo.generate.printing.code import render_expression

            rendered_code = render_expression(coupling.equation, format="python")

        else:
            raise ValueError(f"Unsupported render_code format: {format!r}")

        return templater.format_code(rendered_code)

    def report(
        self,
        format: str = "markdown",
        outputfile: str | None = None,
        parameters: bool = True,
        equations=None,
        inputs=(),
        reorder: bool = False,
    ) -> str:
        """Render a human-readable markdown (or pdf) report for this coupling.

        Includes pre/post expressions, the full assembled coupling equation (``Coupling.equation``), and the parameter table.

        Args:
            format: ``markdown``/``md`` or ``pdf``.
            outputfile: Where to write the rendering, if anywhere.
            parameters: Emit the parameter table. A host report that already glossaries these symbols passes ``False`` — a study's Methods lists them beside the model's, so the table here would repeat rows the reader has just read, uncaptioned and unnumbered.
            inputs: The model inputs the coupling feeds, which name its equation (:func:`tvbo.report.document.report.coupling_latex`); without them it prints its right-hand side alone.
            equations: A ``tvbo.report.document.report.Equations`` to number and anchor the coupling equation with. Without one it renders bare, and in a study report that is the only unnumbered equation on the page — the reader can cite every state equation and not the coupling that joins them.
            reorder: Print the terms in SymPy's canonical order rather than as the recipe writes them (:func:`tvbo.report.document.report.equation_latex`).
        """
        from tvbo.generate import templates

        fmt = format.lower()
        if fmt not in ("markdown", "md", "pdf"):
            raise ValueError("format must be one of: markdown, md, pdf")

        template = templates.lookup.get_template("tvbo-report-coupling.md.mako")
        md = template.render(coupling=self, parameters=parameters, equations=equations, inputs=inputs, reorder=reorder)

        if outputfile:
            if fmt == "pdf":
                from tvbo.report.document import report as _report

                _report.to_pdf(md, outputfile)
            else:
                with open(outputfile, "w", encoding="utf-8") as f:
                    f.write(md)
        return md

    def generate_report(self, format: str = "markdown", outputfile: str | None = None) -> str:
        """Backward-compatible alias for :meth:`report`."""
        return self.report(format=format, outputfile=outputfile)

    def execute(self, format="tvb", alt_label=None, **kwargs):
        """Render, execute, and instantiate this coupling for a backend.

        Renders the coupling code via `render_code`, executes it, and returns the resulting runtime object.

        Args:
            format: Target backend. `"tvb"` returns an instantiated TVB coupling object; `"tvboptim"`/`"tvb-optim"` returns an instantiated tvboptim coupling class; `"python"` returns a `sympy.lambdify`-based callable for the coupling equation.
            alt_label: Alternative name to instantiate the coupling under (TVB backend only).
            **kwargs: Constructor arguments forwarded to the instantiated coupling object.

        Returns:
            The instantiated backend coupling object, or a callable for the `"python"` format.
        """
        from tvbo.generate.printing import templater

        fmt = format.lower()
        if fmt == "tvb":
            local_vars = {}
            exec(self.render_code(alt_label=alt_label), templater.exec_globals, local_vars)
            return local_vars[self.name if not alt_label else alt_label](**kwargs)

        if fmt in ("tvboptim", "tvb-optim"):
            namespace = {}
            exec(self.render_code(format="tvboptim"), namespace)
            return namespace[self.name](**kwargs)

        if fmt == "python":
            from sympy import Symbol, lambdify

            return lambdify(
                [Symbol("x"), Symbol("g"), Symbol("N"), Symbol("i")] + [Symbol(p) for p in self.parameters],
                self.equation,
            )

    @property
    def ontoclass(self):
        """The ontology `Coupling` class matching this coupling's name, or `None` if not found."""
        from tvbo.explore.ontology import query

        try:
            hits = query.label_search(self.name, root_class="Coupling") if getattr(self, "name", None) else []
            return hits[0] if hits else None
        except Exception:
            return None

    @property
    def pre(self):
        """The parsed pre-summation expression of the coupling function."""
        from tvbo.specify.equations.expression import parse_eq

        return parse_eq(self.pre_expression)

    @property
    def post(self):
        """The parsed post-summation expression of the coupling function, the default where none is declared."""
        from tvbo.specify.equations.expression import parse_eq

        return parse_eq(self.fill_post_expression().post_expression)

    def global_scaling(self) -> str | None:
        """The name of the parameter this coupling declares its global coupling scaling, or ``None`` when it declares none.

        A parameter is the global scaling when its ``instance_of`` names ``tvbo:GlobalCouplingScaling``, whatever the parameter is called; a ``G`` without that declaration is an ordinary parameter, a drive or a gain. The class is recognised by its IRI, so naming it never reads the ontology; any other ``tvbo:`` class is looked up there, and a class of another namespace (``neuroml:``, an OBO term) is a membership this rule leaves alone.

        Raises:
            ValueError: a parameter's ``instance_of`` names a ``tvbo:`` term that is not a class of the TVB-O ontology, or two parameters are declared the global scaling.
        """
        from tvbo.explore.database import NAMESPACE as TVBO_NAMESPACE
        from tvbo.explore.ontology.query import class_at_iri, tvbo_iri
        from tvbo.specify.records import keyed_items

        scaling_class = TVBO_NAMESPACE + "GlobalCouplingScaling"
        scalings = []
        for name, parameter in keyed_items(self.parameters, "parameters"):
            classes = {str(reference): tvbo_iri(reference) for reference in getattr(parameter, "instance_of", None) or []}
            for reference, iri in classes.items():
                if iri in (None, scaling_class):
                    continue
                if class_at_iri(iri) is None:
                    raise ValueError(
                        f"coupling {self.name!r} declares its parameter {str(name)!r} an instance of {reference!r}, which is not a class of the TVB-O ontology."
                    )
            if scaling_class in classes.values():
                scalings.append(str(name))
        if len(scalings) > 1:
            raise ValueError(
                f"coupling {self.name!r} declares {len(scalings)} parameters its global coupling scaling ({', '.join(scalings)}); a coupling has at most one."
            )
        return scalings[0] if scalings else None

    def fill_function(self):
        """Fill the coupling in place from the function it names, and return it.

        A coupling is keyed by its role in the network ('excitatory', 'delayed'), so the function it instantiates is what its ``iri`` states, written ``iri:`` or under the older spelling ``type:``, else its ``name`` (:meth:`IriEnrichable.enrich`). One that already carries its pre-expression names nothing to fill.
        """
        return self if getattr(self, "pre_expression", None) else self.enrich()

    def fill_post_expression(self):
        """This coupling with the default post-expression where it declares none, as a new record (this one where it declares one), with a warning when its global scaling acts twice; this coupling is left as it is.

        The default is the declared global scaling times the summed input, ``K * gx`` for a parameter ``K`` declared an instance of ``tvbo:GlobalCouplingScaling``, and ``gx`` where no parameter is. `elaborate` states it in the record every backend reads. The warning names the coupling and its scaling when the scaling appears in the pre-expression and in the post-expression, in a right-hand side or a branch, the default included, since it then scales the coupling twice.

        Raises:
            ValueError: :meth:`global_scaling` refuses the coupling's declarations.
        """
        import warnings

        from tvbo.specify.equations.expression import referenced

        scaling = self.global_scaling()
        filled = self
        if self.post_expression is None:
            filled = self.model_copy(update={"post_expression": self._default_post_expression(scaling)})
        post = str(filled.post_expression.rhs)
        if (
            scaling
            and referenced([scaling], *_texts(filled.pre_expression))
            and referenced([scaling], *_texts(filled.post_expression))
        ):
            warnings.warn(
                f"coupling {self.name!r} applies its global coupling scaling `{scaling}` twice, in its pre-expression and in its post-expression `{post}` (`{scaling} * gx` where a coupling declares none); keep `{scaling}` in one of the two.",
                stacklevel=1,  # this line, so the default filter shows it once per coupling whichever caller fills it
            )
        return filled

    def _default_post_expression(self, scaling):
        """The post-expression of a coupling that declares none, ``K * gx`` for its global scaling *scaling* (:meth:`global_scaling`) and ``gx`` for none."""
        return _dm().Equation(rhs=f"{scaling} * gx" if scaling else "gx")

    def refuse_unread(self, read_by_events):
        """Refuse the coupling when one of its parameters is read by nothing, and return it.

        *read_by_events* names the parameters the experiment's edge events read or set (:func:`event_parameters`). A parameter is read by such an event, by the pre-expression, the post-expression, the coupling function, an observed variable or the equation of a parameter that is itself read, in a right-hand side or in a branch; one read by none of them is refused, since setting, sweeping or fitting it would change nothing. The reads close to a fixed point, so ``b`` in ``a = 2 * b`` is read once ``a`` is, and a parameter's own equation never counts toward itself. One error names every parameter left unread, the ones taken from the curated function its ``iri`` names included. The post-expression is the one the coupling declares, else the default :meth:`fill_post_expression` gives it, so the default's read of its global scaling counts whether or not the coupling was filled first.

        Raises:
            ValueError: a parameter of the coupling is read by none of its expressions and none of those events.
        """
        from tvbo.specify.equations.expression import referenced
        from tvbo.specify.records import keyed_items

        parameters = keyed_items(self.parameters, "parameters")
        names = [str(name) for name, _ in parameters]
        starts = {str(name): _texts(getattr(parameter, "equation", None)) for name, parameter in parameters}
        observed = [variable.equation for _, variable in keyed_items(getattr(self, "observed", None), "observed")]
        post = getattr(self, "post_expression", None)
        if post is None:
            post = self._default_post_expression(self.global_scaling())
        expressions = [
            getattr(self, "pre_expression", None),
            post,
            getattr(self, "coupling_function", None),
            *observed,
        ]
        read = set(read_by_events) | set(referenced(names, *(text for equation in expressions for text in _texts(equation))))
        frontier = read
        while frontier:
            texts = [text for name in frontier for text in starts.get(name, [])]
            frontier = set(referenced([name for name in names if name not in read], *texts))
            read |= frontier
        unread = [name for name in names if name not in read]
        if unread:
            source = f", built from `{self.iri}`," if getattr(self, "iri", None) else ""
            raise ValueError(
                f"coupling {self.name!r}{source} has the parameter{'s' if len(unread) > 1 else ''} {', '.join(map(repr, unread))}, which none of its expressions and no event on the network's edges reads, the post-expression `{post.rhs}` included; use a parameter in an expression or name it in an edge event's `condition_parameters` or `affect_parameters`, or declare it `instance_of: [tvbo:GlobalCouplingScaling]` and leave out the post-expression, so that the default post-expression scales the summed input by it."
            )
        return self

    @property
    def equation(self):
        """The full assembled global coupling equation (pre and post combined), or `None` if it cannot be built."""
        from tvbo.specify.sources.ontology import generate_global_coupling_function

        try:
            pre = self.pre
            post = self.post
            if pre is None or post is None:
                return None
            return generate_global_coupling_function(pre, post)
        except Exception:
            return None

    @staticmethod
    def _edge_indexing(delays=False):
        """The receiving node, the node count, and the forms a symbolic coupling writes an edge in.

        Returns ``(i, n, summed, incoming, local)``. ``n`` is the node count under tvbo's name for that axis, ``n_nodes``, so a coupling parameter named ``N`` is never read as it. ``summed(term)`` is ``term`` weighted by ``w[i, j]`` and summed over every node ``j``, its last index ``n - 1`` held unevaluated so it prints in that order. ``incoming`` and ``local`` take a state's name and give it at the summed and at the receiving node: under *delays* each is a function of the time it is read at, ``theta_j(t - tau[i, j])`` and ``theta_i(t)``, sympy's notation for a quantity in time; otherwise ``theta[j]`` and ``theta[i]``.
        """
        from sympy import Add, Function, IndexedBase, Sum, Symbol, symbols

        from tvbo.specify.elaboration.dims import N_NODES

        i, j, n = symbols(f"i j {N_NODES}")
        t, tau, w = Symbol("t"), IndexedBase("tau"), IndexedBase("w")

        def summed(term):
            return Sum(w[i, j] * term, (j, 0, Add(n, -1, evaluate=False)))

        def incoming(sn):
            return Function(f"{sn}_j")(t - tau[i, j]) if delays else IndexedBase(sn)[j]

        def local(sn):
            return Function(f"{sn}_i")(t) if delays else IndexedBase(sn)[i]

        return i, n, summed, incoming, local

    def symbolic(self, delays=False, model=None, row=0):
        """Full symbolic coupling equation with proper indexed state variables.

        Resolves all expression styles (``theta_j``/``theta_i``, ``x_j``/``x_i``, ``incoming_states``/``local_states``) into the states at either end of an edge and wraps the pre-expression in a weighted summation over connected nodes (:meth:`_edge_indexing`). A parameter that takes a value per node, by its declared layout (:func:`tvbo.specify.elaboration.optimization.layout`), is written ``a[i]`` in the post-expression, which is evaluated at the receiving node.

        Parameters
        ----------
        delays : bool
            If True, every state is read at its time, the incoming one delayed: ``y1_j(t - tau[i, j])`` and ``y1_i(t)`` instead of ``y1[j]`` and ``y1[i]``.
        model : Dynamics, optional
            The model the coupling couples, which says what a coupling that declares no states transmits, as a curated coupling written in ``x_j`` and ``x_i`` does not; without it those stay as written.
        row : int
            The row of the coupling's output to show, the one `tvbo.specify.elaboration.coupling.wiring` feeds an input: ``x_j`` stands for the row-th gathered state, and ``x_i`` for the row-th local state where there are as many.

        Returns:
        -------
        sympy.Expr
            E.g. ``a*Sum(w[i, j]*sin(theta[j] - theta[i]), (j, 0, n_nodes - 1))``

        Notes:
        -----
        The names bind as `tvbo.specify.elaboration.coupling.bind` binds them for every backend: ``x_j`` and a gathered state's bare name or ``<state>_j`` are the source node's, ``x_i`` and ``<state>_i`` the target's, ``x_i`` standing for the local states, else the gathered ones. Parsing and substitution both stay inside ``evaluate(False)`` so that sympy neither canonicalizes signs nor reorders an ``Add`` before the states are indexed. In the factored case a bare state name refers to the summed (``j``) node even where it is declared ``local``; only an explicit ``_i`` stays local.
        """
        import sympy as sp
        from sympy import IndexedBase, Symbol

        from tvbo.specify.elaboration.coupling import bind
        from tvbo.specify.elaboration.dims import N_NODES
        from tvbo.specify.elaboration.optimization import layout
        from tvbo.specify.equations.expression import parse_eq

        post_expression = self.fill_post_expression().post_expression
        i, n, summed, _incoming, _local = self._edge_indexing(delays)
        gx = Symbol("gx")

        binding = bind(model, self)
        states = dict.fromkeys(binding.states + binding.gathered)
        subs_map = {Symbol(sn): _incoming(sn) for sn in binding.gathered if sn not in binding.parameters}
        subs_map.update({Symbol(f"{sn}_j"): _incoming(sn) for sn in binding.gathered})
        subs_map.update({Symbol(f"{sn}_i"): _local(sn) for sn in states})
        if binding.gathered:
            subs_map[Symbol("x_j")] = _incoming(binding.gathered[min(row, len(binding.gathered) - 1)])
            subs_map[Symbol("incoming_states")] = _incoming(binding.gathered[0])
        if binding.x_i_states:
            subs_map[Symbol("x_i")] = _local(binding.x_i_states[min(row, len(binding.x_i_states) - 1)])
            subs_map[Symbol("local_states")] = _local(binding.x_i_states[0])

        local_dict = {str(k): k for k in subs_map}
        local_dict["gx"] = gx
        local_dict["N"] = n
        for pname in self.parameters or {}:
            local_dict[str(pname)] = Symbol(str(pname))

        with sp.evaluate(False):
            pre_expr = parse_eq(self.pre_expression, local_dict=local_dict)
            post_expr = parse_eq(post_expression, local_dict=local_dict)
            if not isinstance(pre_expr, (list, tuple)):
                pre_indexed = pre_expr.subs(subs_map)

        post_subs = subs_map | {
            Symbol(str(name)): IndexedBase(str(name))[i]
            for name, parameter in (self.parameters or {}).items()
            if layout(parameter)[:1] == (N_NODES,)
        }
        if isinstance(pre_expr, (list, tuple)):
            pre_subs = dict(subs_map)
            for sn in binding.states:
                pre_subs[Symbol(sn)] = _incoming(sn)
            return self._factored_symbolic(pre_expr, post_expr, post_subs, pre_subs, summed)

        edge_sum = summed(pre_indexed)
        with sp.evaluate(False):
            return post_expr.subs(post_subs).subs({gx: edge_sum})

    def _factored_symbolic(self, pre_expr, post_expr, post_subs, pre_subs, summed):
        """Assemble the symbolic form of a factored (vectorized) coupling.

        The k-th pre component is summed into ``gx_k`` and the post recombines them. When the post is linear in the ``gx_k`` — the usual case — this collapses to the canonical single sum ``c = Sum_j w[i,j] * sum_k a_k(x_i) * pre_k(x_j)`` and lets ``trigsimp`` fold the per-edge term; otherwise the explicit ``gx_k = Sum(w * pre_k)`` form is kept. Built outside the caller's ``evaluate(False)`` block so the sum, the coefficients and ``trigsimp`` evaluate.

        A folded odd-trig term is shown in the physics convention ``f(incoming - local)``: sympy canonicalises ``f(x_j - x_i)`` to ``-f(x_i - x_j)``, so it is rebuilt positive-first.
        """
        import sympy as sp
        from sympy import Symbol

        pre_k = [comp.subs(pre_subs) for comp in pre_expr]
        gxk = [Symbol(f"gx_{k}") for k in range(len(pre_k))]
        post_indexed = post_expr.subs(post_subs)
        coeffs = [post_indexed.coeff(g) for g in gxk]
        if sp.expand(post_indexed - sum(a * g for a, g in zip(coeffs, gxk, strict=True))) == 0:
            edge = sp.trigsimp(sum(a * p for a, p in zip(coeffs, pre_k, strict=True)))
            c0, rest = edge.as_coeff_Mul()
            odd = (sp.sin, sp.tan, sp.sinh, sp.tanh)
            if c0 == -1 and getattr(rest, "func", None) in odd and rest.args[0].is_Add:
                terms = sorted(
                    (-t for t in rest.args[0].as_ordered_terms()),
                    key=lambda t: t.could_extract_minus_sign(),
                )
                with sp.evaluate(False):
                    edge = rest.func(sp.Add(*terms, evaluate=False))
            return summed(edge)
        return post_indexed.subs({g: summed(p) for g, p in zip(gxk, pre_k, strict=True)})

    def summed_inputs(self, delays=False):
        """Summed inputs ``gx_k`` of a factored / vectorized coupling.

        A factored coupling emits a *list* pre-expression whose k-th component is summed over the graph into ``gx_k = Sum_j w[i,j] * (c_pre)_k(x_j)``, which the post-expression then recombines. Returns ``[(gx_k, sum_expr), ...]`` so a report can state precisely what ``gx_0``, ``gx_1``, … mean; empty for a scalar coupling.
        """
        import sympy as sp
        from sympy import Symbol

        from tvbo.specify.equations.expression import parse_eq

        with sp.evaluate(False):
            pre = parse_eq(self.pre_expression)
        if not isinstance(pre, (list, tuple)):
            return []

        _, _, summed, _incoming, _ = self._edge_indexing(delays)
        states = {str(s) for s in (self.incoming_states or [])} | {str(s) for s in (self.local_states or [])}

        # In a summed pre a bare state (or its `_j` alias) is the incoming (j) node.
        subs = {}
        for sn in states:
            subs[Symbol(sn)] = _incoming(sn)
            subs[Symbol(f"{sn}_j")] = _incoming(sn)
        return [(Symbol(f"gx_{k}"), summed(comp.subs(subs))) for k, comp in enumerate(pre)]

    def plot(self, weights=None, node_idx=0, xs=None, ax=None, **kwargs):
        """Plot the coupling output against a single input state component.

        Lambdifies the assembled coupling `equation` and evaluates it while sweeping one node's state over `xs`, holding the other components fixed.

        Args:
            weights: Connectivity weight matrix. If omitted, a random 3x3 matrix with a zeroed diagonal is used.
            node_idx: Plotting gate only. When not `None` (the default is `0`) the plot is drawn; the value is not otherwise used, as the swept component is always index 0. Pass `None` to skip plotting.
            xs: Values to sweep the selected state component over. Defaults to 100 points on the interval `[-2, 2]`.
            ax: Matplotlib axes to draw on. If omitted, a new figure is created and returned.
            **kwargs: Accepted for signature flexibility; currently unused.

        Returns:
            The created Matplotlib figure when `ax` is omitted and `node_idx` is not `None`; otherwise `None`.
        """
        import matplotlib.pyplot as plt
        import sympy as sp

        if node_idx is None:
            return None

        if weights is None:
            weights = np.random.normal(loc=0.0, scale=1.0, size=(3, 3))
            np.fill_diagonal(weights, 0)

        i, N = sp.symbols("i N", integer=True)
        x = sp.IndexedBase("x")
        g = sp.IndexedBase("g")

        used_param_names = sorted(name for name in self.parameters if sp.Symbol(name) in self.equation.free_symbols)
        param_syms = tuple(sp.symbols(used_param_names))
        f = sp.lambdify((x, g, i, N) + param_syms, self.equation, modules="numpy")

        if xs is None:
            xs = np.linspace(-2.0, 2.0, 100)

        varnames = f.__code__.co_varnames
        params = {p: self.parameters[p].value for p in used_param_names if p in varnames}

        ys = []
        for xv in xs:
            x_tmp = xs.copy()
            x_tmp[0] = xv
            ys.append(f(x_tmp, weights, 1, weights.shape[0], **params))

        return_fig = ax is None
        if return_fig:
            fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(xs, ys)
        ax.set_xlabel("x[0]")
        ax.set_ylabel("y(i)")
        ax.set_title("Coupling vs single input component")
        if return_fig:
            plt.close()
            return fig
