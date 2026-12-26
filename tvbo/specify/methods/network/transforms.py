"""The declared transforms of a network's layers and the matrix functions they name."""

import jax.numpy as jnp
import jax.scipy as jsp

from tvbo.specify.elaboration.connections import transform_target
from tvbo.specify.equations.text import mathematical_values
from tvbo.specify.methods._runtime import datamodel_module
from tvbo.specify.methods.network.edges import precision_of
from tvbo.specify.methods.network.names import FORMER_WEIGHT_NAMES, LENGTH_TARGETS, is_delay_name
from tvbo.specify.methods.network.sources import source_dir_on_path
from tvbo.specify.methods.network.trials import realised_trial, trial_seed
from tvbo.specify.records import keyed_items


def graph_laplacian(M):
    """Combinatorial graph Laplacian ``L = W - diag(rowsum(W))`` of a weight matrix.

    A standard network primitive (diffusive coupling operator): every row of ``L`` sums to zero. Referenced declaratively from a `Network.transforms` entry via ``callable: {module: tvbo.specify.methods.network, name: graph_laplacian}`` — e.g. for a delay/diffusion-coupled Hopf network whose coupling matrix is the Laplacian of the (normalised) connectome. Cannot be expressed in the elementwise symbolic transform path because it needs a diagonal built from the row sums.
    """
    return M - jnp.diag(M.sum(axis=1))


def normalized_graph_laplacian(M):
    """Graph Laplacian of the max-normalised weight matrix: ``L(W / max(W))``.

    The coupling operator for a diffusion-coupled network whose global coupling strength ``G`` is expressed in the max-normalised connectome scale (so ``G`` stays O(0.01–0.1) regardless of the raw streamline-count magnitude). Referenced via ``callable: {module: tvbo.specify.methods.network, name: normalized_graph_laplacian}``.
    Equivalent to the reference two-liner ``W = W / W.max(); L = W - diag(W.sum(1))``.
    """
    return graph_laplacian(M / jnp.max(M))


def max_row_sum_normalized(M):
    """The weight matrix divided by its largest row sum, ``W / max(rowsum(W))``.

    The normalisation the multiscale DBS network models used: the strongest total input any node receives becomes 1, so the global coupling ``G`` is expressed against the largest afferent load rather than against the largest single edge. Referenced via ``callable: {module: tvbo.specify.methods.network, name: max_row_sum_normalized}``. A row sum is not expressible in the elementwise symbolic transform path, which is why this is a callable.
    """
    return M / jnp.max(M.sum(axis=1))


class Transforms:
    """The transforms a network declares on its layers, applied when a layer is read."""

    def sourced_transform_arguments(self, target: str) -> dict:
        """The ``used:`` arguments of the transforms on *target*, as ``{argument name: reference}``.

        Solver code generated for this network binds each by name from the arrays its run hands it, so within one target's chain a name means one reference; two transforms giving one name to different references raises.
        """
        refs: dict = {}
        for t in self.transforms_for(target):
            for name, arg in self._sourced_arguments(t).items():
                if name in refs and refs[name] != arg.used:
                    raise ValueError(
                        f"the transforms on {target!r} declare the argument {name!r} twice with different `used:` references; "
                        "give the second its own name."
                    )
                refs[name] = arg.used
        return refs

    def sourced_transform_data(self, target: str) -> dict:
        """The array each ``used:`` argument of the transforms on *target* resolves to under the current binding, keyed by argument name."""
        return {
            name: self._sourced(ref, f"transform {target!r}, argument {name!r}")
            for name, ref in self.sourced_transform_arguments(target).items()
        }

    def transforms_for(self, target: str):
        """The declared `transforms:` that retarget *target*, in declaration order.

        The one place the target name is matched, through the names `matrix` resolves the matrix itself by (:meth:`_matrix_names`), so a transform on ``weight`` and one on the edge ``primary_weight`` names both apply to the weights, and `matrix("weight")` and `matrix` of that edge cannot disagree about whether a transform applies. A transform aimed at a name a weight is often given and no layer of this network has (:data:`FORMER_WEIGHT_NAMES`) is refused naming it, since it would apply to nothing. Both the runtime and the emitters that inline a transform into a generated script select through this.

        Args:
            target: Edge property a transform retargets, e.g. `"weight"` or `"length"`.

        Returns:
            List of `Function` transforms declared against *target*.
        """
        unheld = set(FORMER_WEIGHT_NAMES) - {str(n).lower() for n in self.matrix_names}
        unheld -= {str(getattr(e, "label", "") or "").lower() for e in self.edges or []}
        aimed = [str(transform_target(t)) for t in self.transforms or []]
        stray = next((name for name in aimed if name.lower() in unheld), None)
        if stray is not None:
            raise ValueError(
                f"A transform of this network is aimed at {stray!r}, which no layer of it is: the weights are the 'weight' edge, or the edge "
                f"`primary_weight` names. Aim it at the weights with `name: weight`, or, for a transform after the first, a name of its own and `output: weight`."
            )
        names = self._matrix_names(target)
        return [t for t in (self.transforms or []) if str(transform_target(t)).lower() in names]

    def transform_expression(self, func):
        """A transform's equation as a sympy expression, with its arguments substituted.

        Shared by the runtime and by codegen so a spec resolves to the same expression on both paths. Scalar values come from `Function.arguments`, falling back to `Equation.parameters` for legacy specs.

        An argument declared without a value substitutes nothing and its symbol survives, so the caller reports it as an undeclared name. Substituting the `None` instead raises `SympifyError: None`, which names neither the transform nor the argument.

        Args:
            func: The `Function` transform.

        Returns:
            A `(expression, mask_bindings)` pair; the expression is `None` when *func* declares no equation (a callable-based transform) or it does not parse. Each mask binding is evaluated once, before the expression that reads it.
        """
        eq = getattr(func, "equation", None)
        if eq is None:
            return None, {}
        from tvbo.specify.equations.expression import parse_eq

        arg_values: dict = {}
        for name, a in (getattr(func, "arguments", {}) or {}).items():
            arg_values[name] = getattr(a, "value", None)
        if getattr(eq, "parameters", None):
            for pname, pval in eq.parameters.items():
                arg_values.setdefault(pname, getattr(pval, "value", pval))

        from tvbo.specify.elaboration.transforms import prepare

        exp = parse_eq(eq)
        if exp is None:
            return None, {}
        subs_map = {s: arg_values[str(s)] for s in exp.free_symbols if arg_values.get(str(s)) is not None}
        exp = exp.subs(mathematical_values(subs_map)) if subs_map else exp

        return prepare(exp, what=f"transform {transform_target(func) or '?'!r}")

    def _transform_operand(self, func, M, dt: float | None = None):
        """A resolver from a transform symbol to the live array it names.

        The transform's own target binds to *M*, the value flowing through the chain, so a second transform in a chain sees the first one's output — and so a length-target transform does not re-enter itself by asking the network for the matrix it is busy producing. An argument declared with ``used:`` binds to the array that reference names (:meth:`_sourced`), which is how a transform reads a cohort aggregate. In a transform on ``delay`` the name ``dt`` binds to *dt*, the integration step (`_integration_step`). Every other edge attribute binds to the network's stored matrix through the same :func:`tvbo.specify.elaboration.connections.edge_label` the emitters use, and a declared per-node parameter binds as an ``(n, 1)`` column, so ``weight / roi_size`` divides each target row by that region's size and broadcasts across the source axis.
        """
        from tvbo.specify.elaboration.connections import edge_label

        target = edge_label(transform_target(func)) or transform_target(func)
        own = set(self._matrix_names(target))
        sourced = self._sourced_arguments(func)

        def resolve(name):
            if str(name) in sourced:
                return self._sourced(sourced[str(name)].used, f"transform {target!r}, argument {name!r}")
            if str(name) == "dt" and is_delay_name(target):
                return self._integration_step(dt)
            label = edge_label(name) or name
            if str(label).lower() in own:
                return M
            stored = self.matrix(label, format="dense")
            if stored is not None:
                return stored
            vec = self.node_parameter_vectors.get(name)
            if vec is None or vec.shape[0] != M.shape[0]:
                return None
            return jnp.asarray(vec).reshape(-1, 1)

        return resolve

    def _integration_step(self, dt: float | None) -> float:
        """*dt* as a transform on ``delay`` reads it, or a ``ValueError`` saying that the step is missing: a network asked on its own has none, and a stand-in would shift every delay without a trace."""
        if dt is None:
            raise ValueError(
                f"a transform on `delay` of {self} names `dt`, the integration step, and the network was asked for its delays without one. Ask through the experiment that runs the network, or pass the step: calculate_delays(dt=...)."
            )
        return float(dt)

    def refuse_transforms_without_a_layer(self) -> None:
        """Raise where a ``transforms:`` entry targets a layer this network does not have, since it would be accepted and never applied.

        A target has a layer when it is the weights (which a bare node set answers too), when it spells the length or the delay and the network carries tract lengths or delays, when a matrix of that name is in hand or on file, when an entry under ``edges:`` carries that label, or when an explicit edge declares a parameter of that name. Decided from the header and the declaration, without reading a value. A network whose graph is generated in the emitted code is not checked, because its layers do not exist before that code runs, and a target that is a name a weight is often given is left to `transforms_for`, which names the remedy.
        """
        if not self.transforms or getattr(self, "graph_generator", None) is not None:
            return
        from tvbo.specify.elaboration.connections import edge_label

        held = None
        for transform in self.transforms:
            target = edge_label(transform_target(transform)) or transform_target(transform)
            if target is None or str(target).lower() in FORMER_WEIGHT_NAMES:
                continue
            names = self._layer_names(target)
            if "weight" in names:
                continue
            if held is None:
                held = {str(name).lower() for name in self.matrix_names} | {
                    str(getattr(edge, "label", "") or "").lower() for edge in self.edges or []
                }
            if set(names) & held:
                continue
            if (is_delay_name(target) and self.delay_source() is not None) or self.carries(target):
                continue
            raise ValueError(
                f"{self} declares a transform on {str(target)!r} and has no layer of that name (it holds {', '.join(sorted(held - {''})) or 'no edge matrix'}), so the transform would never be applied. Name the layer it rewrites (weight, length, delay, or an edge matrix this network holds), or add that layer."
            )

    def _apply_transform(self, M, func, dt: float | None = None):
        """Apply a Function transform to matrix *M*, at *M*'s precision (`precision_of`).

        Supports equation-based (symbolic) or callable-based (software) transforms via the Function class. *dt* is the integration step a transform on ``delay`` may name (`_transform_operand`); a callable on ``delay`` that takes a ``dt`` argument is handed it.
        """
        # Callable-based transform
        c = getattr(func, "callable", None)
        if c is not None:
            import importlib
            import inspect

            # Make the recipe's source dir importable so a transform callable can live beside the study YAML, mirroring the builder injection in _resolve_from_graph_generator.
            with source_dir_on_path(getattr(self, "_source_dir", None)):
                mod = importlib.import_module(c.module)
                fn = getattr(mod, c.name)
                kwargs = {str(name): getattr(arg, "value", None) for name, arg in keyed_items(func.arguments, "arguments")}
                for name, arg in self._sourced_arguments(func).items():
                    kwargs[name] = self._sourced(arg.used, f"transform {transform_target(func)!r}, argument {name!r}")
                trial = realised_trial(self)
                if trial is not None and kwargs.get("seed") is not None:
                    kwargs["seed"] = trial_seed(kwargs["seed"], trial)
                sig = inspect.signature(fn)
                accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                if "network" in sig.parameters or accepts_var_kw:
                    kwargs.setdefault("network", self)
                # Inject L only when asked. For a length-target transform ``M`` IS the lengths, so use it directly — reading ``self.lengths_matrix`` here would re-enter this same transform (infinite recursion).
                if "L" in sig.parameters:
                    _is_length = transform_target(func) in LENGTH_TARGETS
                    kwargs.setdefault("L", M if _is_length else self.lengths_matrix)
                if "dt" in sig.parameters and "dt" not in kwargs and is_delay_name(transform_target(func)):
                    kwargs["dt"] = self._integration_step(dt)
                with precision_of(M):
                    return fn(M, **kwargs)

        # Equation-based transform
        exp, masks = self.transform_expression(func)
        if exp is None:
            return M
        from tvbo.generate.printing.code import render_expression
        from tvbo.specify.elaboration.transforms import edge_symbols, runtime_env

        with precision_of(M):
            env = runtime_env(self._transform_operand(func, M, dt), edge_symbols(exp, masks), jnp, jsp)
            for symbol, mask in masks.items():
                env[str(symbol)] = eval(render_expression(mask, format="jax"), env)
            code_str = render_expression(exp, format="jax")
            if isinstance(code_str, str):
                M = eval(code_str, env)
        return M

    def add_transform(self, target: str, equation_rhs: str | None = None) -> None:
        """Append a matrix transform for a named edge property.

        Transforms are applied in order when the matrix is accessed via ``matrix()`` or ``weights_matrix``.

        Parameters
        ----------
        target : str
            Edge property name (e.g. ``"weight"``, ``"length"``, ``"fc"``).
        equation_rhs : str, optional
            Right-hand side of the transform equation, written over the network's own edge attributes — ``weight``, ``length``, or ``network.edges.<label>``. The attribute named by *target* is the value under transform. Defaults to min-max normalisation of *target*. A reduction may be scoped by a boolean predicate, written either as a subscript or as a second argument.

        Examples:
        --------
        ```python
        sc = Network(parcellation={"atlas": {"name": "DesikanKilliany"}})
        sc.add_transform("weight", "weight / max(weight)")
        sc.add_transform("weight", "weight / mean(weight[weight > 0])")
        sc.add_transform("weight", "weight / mean(weight, weight > 0)")
        ```
        """
        if equation_rhs is None:
            equation_rhs = f"({target} - min({target})) / (max({target}) - min({target}))"
        if self.transforms is None:
            self.transforms = []
        self.transforms.append(
            datamodel_module().Function(
                name=target,
                equation=datamodel_module().Equation(rhs=equation_rhs),
            )
        )
