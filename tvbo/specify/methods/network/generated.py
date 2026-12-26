"""A network its graph generator draws: which procedure or library function a name stands for and the network it returns."""

from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from tvbo.specify.methods._runtime import _dm
from tvbo.specify.methods.network.layers import _resident_form
from tvbo.specify.methods.network.names import _array_key
from tvbo.specify.methods.network.nodes import _generated_positions
from tvbo.specify.methods.network.sources import _source_dir_on_path
from tvbo.specify.methods.network.trials import _realised_trial, trial_seed
from tvbo.specify.records import normalize_params


class Generated:
    """A network its graph generator draws: which procedure or library function a name stands for and the network it returns."""

    def _has_graph_generator(self) -> bool:
        """True if this Network has a resolvable GraphGenerator.

        A GraphGenerator is resolvable when *any* of:

        * `graph_generator.builder` is an explicit Callable (inline Python builder);
        * `graph_generator.type` matches a curated entry whose symbolic `procedure:` block the generic engine can evaluate (the standard path for built-in generators like RandomReservoir, WeightShuffle, …);
        * that curated entry declares a `bindings.python.callable` (the library-wrapper escape hatch);
        * that curated entry declares a `bindings.networkx` constructor (a library generator such as Cycle or Watts–Strogatz, built by `tvbo.specify.methods.network.generators.catalog.library_weights`).
        """
        gg = getattr(self, "graph_generator", None)
        if gg is None:
            return False
        if getattr(gg, "builder", None) is not None:
            return True
        if self._db_procedure_for(gg) is not None:
            return True
        return self._db_python_binding_for(gg) is not None or self._db_networkx_binding_for(gg) is not None

    # Cache the curated GraphGenerator YAML entry by type so `_is_materialized` / `_resolve` don't re-read+parse the same generator from disk on every network (a reservoir net resolves one per subnetwork). A missing entry is cached as None to avoid repeat lookups.
    _GG_ENTRY_CACHE: ClassVar[dict[str, dict[str, Any] | None]] = {}

    @classmethod
    def _db_generator_entry(cls, gg) -> dict[str, Any] | None:
        """Load and memoise the curated GraphGenerator YAML entry for `gg`.

        Returns the raw entry dict (carrying ``procedure``, ``parameters``, ``bindings``, …), or None when the type matches no curated entry — so codegen-only / unknown generators don't trigger resolver errors at load. A type several entries answer to raises and caches nothing.
        """
        import yaml

        from tvbo.explore.database import resolve as registry_resolve

        gtype = getattr(gg, "type", None)
        if not gtype:
            return None
        key = str(gtype)
        if key in cls._GG_ENTRY_CACHE:
            return cls._GG_ENTRY_CACHE[key]
        try:
            entry_path = registry_resolve("GraphGenerator", key)
        except FileNotFoundError:
            cls._GG_ENTRY_CACHE[key] = None
            return None
        with open(entry_path) as f:
            entry = yaml.safe_load(f) or {}
        cls._GG_ENTRY_CACHE[key] = entry
        return entry

    @classmethod
    def _db_python_binding_for(cls, gg) -> dict[str, Any] | None:
        """The `bindings.python` block of `gg`'s curated entry, if any.

        The legacy / escape-hatch path: most generators are now interpreted from their symbolic ``procedure:`` block (see ``_db_procedure_for`` and the generic engine), and only genuine library wrappers keep a python binding.
        """
        entry = cls._db_generator_entry(gg) or {}
        return ((entry.get("bindings") or {}).get("python")) or None

    @classmethod
    def _db_networkx_binding_for(cls, gg) -> dict[str, Any] | None:
        """The `bindings.networkx` block of `gg`'s curated entry, which makes it a library generator (`tvbo.specify.methods.network.generators.catalog.library_weights`), if any."""
        entry = cls._db_generator_entry(gg) or {}
        return ((entry.get("bindings") or {}).get("networkx")) or None

    @staticmethod
    def _callable_kwargs(fn, kwargs, defaults):
        """Drop declared defaults a builder's signature cannot accept.

        A curated entry's declared defaults describe the generator's interface, so they apply to whichever route builds it. A Callable builder, though, may implement only part of that interface — and passing it a default it never declared is a TypeError at the call, blaming the recipe for something the database supplied.

        Only DEFAULT-sourced keys are filtered. A parameter the recipe states explicitly is passed through even when the signature has no place for it, so a typo or a parameter the builder genuinely does not support still fails loudly instead of being dropped on the floor.
        """
        import inspect

        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return kwargs  # builtins / C callables expose no signature
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return kwargs
        return {name: value for name, value in kwargs.items() if name in params or name not in defaults}

    @classmethod
    def _db_procedure_for(cls, gg):
        """The typed ``procedure:`` DAG of `gg`'s curated entry, if any.

        Read from the raw curated YAML and resolved by ``tvbo/specify/methods/network/generators/procedural.py``, which builds the SymPy tree and renders it through the printer tables — the same expressions every other backend emits from.
        """
        entry = cls._db_generator_entry(gg) or {}
        return entry.get("procedure") or None

    def _resolve_from_graph_generator(self, source_dir: str | Path | None) -> None:
        """Materialise the GraphGenerator and copy its result onto self.

        On a network realised per trial, a generator that declares a `seed` is called with the seed :func:`trial_seed` derives from it and the trial it builds, trial 0 outside :meth:`trial_realisations`, and a library generator that declares one is refused, since it draws from that seed itself.

        Four routes, in priority order:

        * **Typed `procedure:` DAG** (preferred) — the curated entry's backend-independent steps, resolved to SymPy and rendered through the printer tables. No per-generator Python.
        * **Explicit `graph_generator.builder`** — a user-supplied inline Callable.
        * **`bindings.python.callable`** — the library-wrapper / documented escape hatch for constructions the primitive set cannot express, handed the network's size as `n_nodes` when it takes that argument.
        * **`bindings.networkx`** — a library generator (Cycle, Watts–Strogatz, …), built by `tvbo.specify.methods.network.generators.catalog.library_weights`, the construction every backend integrates.

        Each route yields a `Network`, a dict with a `weights` key and optionally `lengths`, `node_parameters`, `node_labels` and `node_positions`, or a tuple `(weights, lengths)` / `(weights, lengths, node_params)`.
        `source_dir` is forwarded so Python builders can load companion artefacts.

        The generator supplies the connectome, never the nodes a recipe declares: declared nodes keep their dynamics, parameters, labels and positions, a builder's `node_labels` fills only a label a declared node leaves unset, its `node_positions` only a position, and its per-node parameters only those a node does not declare. `node_positions` is an `(n_nodes, 2)` or `(n_nodes, 3)` array in the network's `distance_unit`, row `i` the position of the node whose weights are row `i`; a 2-D position lies at `z` = 0, and any other shape is refused (:func:`_generated_positions`). Without declared nodes, a generated node keeps a positional label (`node_<i>`) unless the builder names it through a `node_labels` key. A motif whose nodes ARE particular regions (a PPC-PFC pair) has to be able to say so: every keyed selection downstream — an observation's node coord, a figure's `sel: {node: ...}` — resolves against these labels, and `node_0` forces the reader back to binding by index.
        """
        from tvbo.specify.methods.network.generators.catalog import declared_defaults, library_weights

        gg = self.graph_generator
        entry = self._db_generator_entry(gg) or {}

        # Flatten the GraphGenerator's Parameter list to a plain kwargs dict, shared by the DAG and the Python-callable routes. The curated entry's declared defaults sit underneath, so an optional parameter a recipe omits resolves to the value the generator documents rather than to a NameError deep inside a step.
        defaults = declared_defaults(entry)
        kwargs: dict[str, Any] = dict(defaults)
        for p in (gg.parameters or {}).values():
            pname = getattr(p, "name", None)
            if pname is None:
                continue
            val = getattr(p, "value", None)
            if val is None:
                # Distribution-valued parameters (e.g. weight_distribution) carry their spec in the `distribution` slot.
                val = getattr(p, "distribution", None)
            # A Parameter entry carrying neither a value nor a distribution states no value, so the declared default stands. The datamodel cannot distinguish that from an explicit null, and "unset means default" is the reading that matches how a curated entry documents its parameters.
            if val is not None:
                kwargs[pname] = val
        seed = getattr(gg, "seed", None)
        if seed is not None:
            kwargs.setdefault("seed", seed)

        cb = getattr(gg, "builder", None)
        procedure = None if cb is not None else self._db_procedure_for(gg)
        library = (
            cb is None
            and procedure is None
            and self._db_python_binding_for(gg) is None
            and self._db_networkx_binding_for(gg) is not None
        )
        trial = _realised_trial(self)
        if trial is not None and kwargs.get("seed") is not None:
            if library:
                raise ValueError(
                    f"GraphGenerator {gg.type!r} is a library generator, which draws from the `seed` it declares itself, so it cannot be built anew for each trial (`realisation: trial`). Build it through a `builder:` that takes `seed`."
                )
            kwargs["seed"] = seed = trial_seed(kwargs["seed"], trial)

        def size() -> int:
            # Size is the network's, never the generator's: a generator parameter for it would be a second source of truth that can disagree with the network it builds. `_resolve` sets number_of_nodes before reaching here. `not` rather than `is None`: a declared 0 would otherwise fail deep inside the construction on an empty matrix, naming the step rather than the empty network that caused it.
            if not self.number_of_nodes:
                raise ValueError(
                    f"GraphGenerator {gg.type!r} builds an n_nodes x n_nodes network, so "
                    f"`network.number_of_nodes` must be set to a positive count "
                    f"(got {self.number_of_nodes!r})."
                )
            return int(self.number_of_nodes)

        if procedure is not None:
            # Preferred path: resolve the typed DAG (no per-generator Python).
            from tvbo.specify.methods.network.generators.procedural import materialize

            kwargs["n_nodes"] = size()
            result = materialize(procedure, kwargs, seed=seed)
        elif library:
            result = {"weights": library_weights(gg, size())}
        else:
            # Escape hatch: inline Callable or curated python binding.
            if cb is not None:
                module_name = getattr(cb, "module", None)
                func_name = getattr(cb, "name", None)
            else:
                binding = self._db_python_binding_for(gg) or {}
                lib = binding.get("library") or ""
                callable_name = binding.get("callable")
                if not callable_name:
                    raise ValueError(
                        f"GraphGenerator type {gg.type!r} has neither a `procedure:` "
                        f"block nor a `bindings.python.callable` in its database entry, "
                        f"and no inline `builder:` was provided."
                    )
                if not lib:
                    raise ValueError(
                        f"GraphGenerator type {gg.type!r} declares a `bindings.python."
                        f"callable` but no `library` — a library-wrapper binding must "
                        f"name its fully-qualified module."
                    )
                module_name = lib
                func_name = callable_name
            if not module_name or not func_name:
                raise ValueError(
                    "graph_generator builder must resolve to both `module` and `name` "
                    f"(got module={module_name!r}, name={func_name!r})"
                )

            import importlib
            import inspect

            # Make the YAML source directory importable so builders can live next to the study YAML.
            with _source_dir_on_path(source_dir):
                mod = importlib.import_module(module_name)
                fn = getattr(mod, func_name)
                if cb is None and "n_nodes" in inspect.signature(fn).parameters:
                    kwargs["n_nodes"] = size()
                result = fn(**self._callable_kwargs(fn, kwargs, defaults))

        # Accept a Network, a dict, or a (weights, lengths[, node_params]) tuple.
        if isinstance(result, _dm().Network):
            for attr in ("nodes", "edges", "number_of_nodes", "descriptor", "mesh"):
                val = getattr(result, attr, None)
                if val is not None:
                    setattr(self, attr, val)
            store = getattr(result, "_store", None)
            if store is not None:
                self._store = store
            self._get_arrays().update(result._get_arrays())
        else:
            # Two shapes accepted: dict with `weights` (and optional `lengths`, `node_parameters`, `node_labels`, `node_positions`), or tuple `(weights, lengths[, node_params])`.
            node_labels = node_positions = None
            if isinstance(result, dict):
                if "weights" not in result:
                    raise TypeError("graph_generator materialiser dict must include a `weights` key.")
                weights = _resident_form(result["weights"])
                lengths = _resident_form(result["lengths"]) if result.get("lengths") is not None else None
                node_params = result.get("node_parameters") or result.get("node_params") or None
                node_labels = result.get("node_labels")
                if node_labels is not None and len(node_labels) == 0:  # emptiness by length: a label array has no truth value
                    node_labels = None
                node_positions = result.get("node_positions")
            elif isinstance(result, tuple) and len(result) in (2, 3):
                weights = _resident_form(result[0])
                lengths = _resident_form(result[1]) if result[1] is not None else None
                node_params = result[2] if len(result) == 3 else None
            else:
                raise TypeError(
                    "graph_generator builder must return a Network, a dict with "
                    "a `weights` key, or a (weights, lengths) / (weights, lengths, "
                    "node_params) tuple."
                )
            n_nodes = weights.shape[0]
            self.number_of_nodes = n_nodes
            if node_labels is not None and len(node_labels) != n_nodes:
                raise ValueError(
                    f"graph_generator returned {len(node_labels)} node_labels for a "
                    f"{n_nodes}-node weight matrix; one label per node is required."
                )
            positions = None if node_positions is None else _generated_positions(node_positions, n_nodes)
            labels = [str(lbl) for lbl in node_labels] if node_labels is not None else [f"node_{i}" for i in range(n_nodes)]
            authored = [] if getattr(self, "_placeholder_nodes", False) else list(self.nodes or [])
            if authored and len(authored) != n_nodes:
                raise ValueError(
                    f"graph_generator {getattr(self.graph_generator, 'type', None)!r} built {n_nodes} nodes for a network that declares {len(authored)}; the declared nodes are the network's."
                )
            for node, label in zip(authored, labels, strict=False):
                if node.label is None and node_labels is not None:
                    node.label = label
            self.nodes = authored or [_dm().Node(id=i, label=labels[i]) for i in range(n_nodes)]
            if positions is not None:
                for node, position in zip(self.nodes, positions, strict=True):
                    if node.position is None:
                        node.position = position
            # The generator supplies the internal weight matrix only. Preserve any declared edges (e.g. cross-layer routing edges on a subnetwork); only default to empty when none were authored.
            if not getattr(self, "edges", None):
                self.edges = []
            self.set_array("edges/weight", weights)
            if lengths is not None:
                self.set_array("edges/length", lengths)
            if node_params:
                # Builder may attach per-node parameters as a dict of {param_name: array of len n_nodes}. Materialise these onto each Node so downstream codegen can consume them.
                for pname, arr in node_params.items():
                    arr = np.asarray(arr)
                    for i in range(n_nodes):
                        if self.nodes[i].parameters is None:
                            self.nodes[i].parameters = {}
                        if pname not in normalize_params(self.nodes[i].parameters):
                            self.nodes[i].parameters[pname] = _dm().Parameter(name=pname, value=float(arr[i]))

    def _fill_produced_matrices(self, arrays: dict) -> None:
        """Resolve every Edge that declares a ``producer:`` into ``arrays``, once.

        A produced matrix is what lets a discrete differential operator or a rule-generated connectome be DECLARED — the recipe states the callable that builds it and stays the single source of truth — where a pre-built file needs a prep step run by hand before the spec can execute at all.

        Filling ``_arrays`` is what makes every accessor see it: they do not agree on one entry point (``matrix`` walks a resolution order, ``weights`` reads ``_arrays`` directly), so resolving in only one of them leaves the other silently falling through to whatever it does when a connectome is missing. A stored array still wins — this never overwrites an existing entry.

        Resolution is the shared one (:mod:`tvbo.specify.sources.param_io`), so a matrix producer caches, fingerprints and reports errors exactly as a parameter's does. One consequence differs from a hand-set matrix: the array is a read-only view of the resolve cache, which several Networks may share, so it is transformed by deriving a new array rather than written into.
        """
        from tvbo.specify.sources import param_io

        for edge in self.edges or []:
            label = str(getattr(edge, "label", "") or "")
            if label and getattr(edge, "used", None) is not None:
                if getattr(edge, "producer", None) is not None:
                    raise ValueError(
                        f"network edge {label!r} declares both `used:` and `producer:`; a layer is read or computed, not both."
                    )
                continue
            if not label or _array_key(label) in arrays or getattr(edge, "producer", None) is None:
                continue
            source_dir = getattr(self, "_source_dir", None)
            produced = param_io.resolve(edge, source_dir=Path(source_dir) if source_dir else None, context=self)
            if produced is None:
                raise ValueError(
                    f"network edge {label!r}: its `producer:` returned nothing. A matrix "
                    "producer must return the (n, n) array or sparse matrix itself, or a "
                    "dict from which `output:` names one."
                )
            self._check_produced_side(label, produced)
            arrays[_array_key(label)] = produced

    def _check_produced_side(self, label: str, produced) -> None:
        """Refuse a square layer a ``producer:`` built for another number of nodes than this network carries, with both counts; a layer that is not square, a projection onto other nodes, is not compared."""
        shape, n = tuple(getattr(produced, "shape", ())), len(self.nodes or [])
        if n and len(shape) == 2 and shape[0] == shape[1] != n:
            selected = getattr(self, "_selected_from", None)
            kept = f" (the {n} its `node_selection` keeps of {selected[1]})" if selected is not None else ""
            raise ValueError(
                f"network edge {label!r}: its `producer:` built a {shape[0]} x {shape[1]} layer for a network of {n} nodes{kept}. A produced layer has a row and a column for each node the network carries."
            )
