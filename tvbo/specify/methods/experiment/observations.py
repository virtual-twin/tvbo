"""The observations an experiment reads from its network and what its fits ask of them."""

from __future__ import annotations

import numpy as np

from tvbo.specify.elaboration.connections import edge_label
from tvbo.specify.methods.experiment.written import _reject_unnamed_members
from tvbo.specify.records import as_list, keyed_items


class Observations:
    """The observations an experiment reads from its network and what its fits ask of them."""

    def _fill_curated_observations(self) -> None:
        """Fill each observation that names a curated model by ``iri`` from that model, and add the helper functions its pipeline calls to ``functions``.

        A curated model may ship the helper functions its pipeline calls; they are collected into a fresh sink, so an experiment with no iri-referenced model keeps its functions table untouched, and a function the experiment already declares wins.
        """
        from tvbo.specify.methods.observation import populate_observation_from_iri

        sink: dict = {}
        for _, observation in keyed_items(getattr(self, "observations", None), "observations"):
            if observation is not None and getattr(observation, "iri", None):
                populate_observation_from_iri(observation, functions_sink=sink)
        if not sink:
            return
        if self.functions is None:
            self.functions = {}
        for k, v in sink.items():
            self.functions.setdefault(k, v)
        _reject_unnamed_members(self)  # a curated model may key a function badly too

    @property
    def network_observation_measures(self) -> dict:
        """Map each network-sourced observation to its network measure.

        Resolves the declarative ``source: [network.observations.<measure>]`` (or ``network.edges.<measure>``) pointer once, in Python, so neither the codegen template nor the runtime re-parse the string. Returns e.g. ``{'fc_target': 'BoldCorrelation'}``; empty when no observation is network-sourced.
        """
        return self._observations_from("network.observations.", "network.edges.")

    def _observations_from(self, *prefixes: str) -> dict:
        """The last part of the first ``source`` of each observation whose source starts with one of *prefixes*, by observation."""
        firsts = {name: next(iter(as_list(obs.source)), None) for name, obs in keyed_items(self.observations, "observations")}
        sources = {name: str(getattr(source, "name", source)) for name, source in firsts.items() if source is not None}
        return {name: source.rpartition(".")[2] for name, source in sources.items() if source.startswith(prefixes)}

    def _validate_network_observations(self) -> None:
        """Hold every ``network.observations.<measure>`` an observation references to the network's ``observational_measures``, where it declares any: names only, no data load, so a measure the network lacks is refused by name instead of failing as a ``NameError`` in generated JAX."""
        measures = self.network_observation_measures
        if not measures or self.network is None:
            return
        declared = set(self.network.observational_measures or [])
        for name, measure in measures.items():
            if declared and measure not in declared:
                raise ValueError(
                    f"Observation '{name}' sources 'network.observations."
                    f"{measure}', but network '{getattr(self.network, 'label', '?')}' "
                    f"declares observational_measures={sorted(declared)}. "
                    f"Add '{measure}' to the network or fix the observation source."
                )

    def _validate_trajectory_observations(self) -> None:
        """Hold each optimization's ``trajectory_observations`` to what can be observed at the saved iterates of a fit.

        They are evaluated at the saved iterates of a single-stage fit, so the experiment has to fit in one stage and the optimization must not refine the front of an exploration, whose seeds each run a fit of their own; and each must name an observation the experiment declares.
        """
        from tvbo.specify.elaboration.optimization import optimization_stages, seed_name

        optimizations = keyed_items(self.optimizations, "optimizations")
        if not any(getattr(optimization, "trajectory_observations", None) for _, optimization in optimizations):
            return
        n_stages = sum(len(optimization_stages(optimization)) for _, optimization in optimizations)
        fronts = {
            str(name)
            for name, exploration in keyed_items(self.explorations, "explorations")
            if str(getattr(exploration, "strategy", None) or "grid") == "nsga2"
        }
        declared = [str(name) for name, _ in keyed_items(self.observations, "observations")]
        for name, optimization in optimizations:
            observed = [str(o) for o in (getattr(optimization, "trajectory_observations", None) or [])]
            if not observed:
                continue
            seed = seed_name(optimization)
            if seed in fronts or n_stages > 1:
                raise ValueError(
                    f"optimization {name!r}: trajectory_observations {observed!r} are observed at the saved iterates of a single-stage fit; "
                    f"{f'it refines the front of exploration {seed!r}' if seed in fronts else f'the experiment fits in {n_stages} stages'}, so drop them or fit in one stage."
                )
            unknown = [o for o in observed if o not in declared]
            if unknown:
                raise ValueError(
                    f"trajectory_observations names {', '.join(map(repr, unknown))}, which the experiment does not declare; its observations are {', '.join(declared) or 'none'}."
                )

    def _validate_optimization_losses(self) -> None:
        """Hold each optimization's loss to calling a name the generated code defines.

        A loss whose ``callable`` names its ``module`` is imported from it; any other loss calls a Function the experiment declares under ``functions:``. A loss naming neither is refused here, naming the optimization and the missing function, rather than generated into a ``loss_fn`` that raises ``NameError`` on its first evaluation.
        """
        from tvbo.specify.elaboration.optimization import loss_callee

        declared = {str(name) for name, _ in keyed_items(self.functions, "functions")}
        for name, optimization in keyed_items(self.optimizations, "optimizations"):
            loss = getattr(optimization, "loss", None)
            if not loss:
                continue
            callee, module = loss_callee(loss)
            if module is None and callee not in declared:
                raise ValueError(
                    f"optimization {name!r}: its loss calls {callee!r}, which no `functions:` entry declares and no `callable: {{module: ...}}` imports; declare {callee!r} under `functions:` or name the module on the loss's `callable:`."
                )

    def _validate_fit_controls(self) -> None:
        """Hold each algorithm's wall-time budget to a positive number of seconds, its budget to a caller that does not trace it (`tvbo.specify.elaboration.optimization.refuse_budget_under_a_trace`), its history interval and stage history to an algorithm that keeps such a history (`refuse_unkept_history`), its tracked quantities to names its history does not keep for itself (`refuse_reserved_tracks`), and each optimization's gradient clip, wall-time budget, history interval and multi-start declaration to what its fit honours (`tvbo.specify.elaboration.optimization.refuse_unhonoured_fit_controls`)."""
        from tvbo.specify.elaboration.optimization import (
            refuse_budget_under_a_trace,
            refuse_nonpositive_budget,
            refuse_reserved_tracks,
            refuse_unhonoured_fit_controls,
            refuse_unkept_history,
        )

        explorations = {str(name): exploration for name, exploration in keyed_items(self.explorations, "explorations")}
        algorithms = {str(name): algorithm for name, algorithm in keyed_items(self.algorithms, "algorithms")}
        for name, algorithm in algorithms.items():
            refuse_nonpositive_budget(f"algorithm {name!r}", getattr(algorithm, "wall_time_budget", None))
        refuse_budget_under_a_trace(algorithms, explorations, self.dataset_on_device())
        refuse_unkept_history(algorithms, explorations, self.dataset_on_device())
        refuse_reserved_tracks(algorithms)
        optimizations = keyed_items(self.optimizations, "optimizations")
        for name, optimization in optimizations:
            refuse_unhonoured_fit_controls(str(name), optimization, explorations, algorithms, len(optimizations))

    def resolve_network_observations(self) -> dict:
        """Resolve network-sourced observations to their matrices.

        Pairs :attr:`network_observation_measures` with the data the network carries (:attr:`Network.observations`), yielding ``{obs_name: matrix}`` ready to pass into the generated ``run_experiment(network_observations=...)``. Raises a clear error if a declared measure's data is absent.
        """
        measures = self.network_observation_measures
        if not measures:
            return {}
        available = self.network.observations if self.network is not None else {}
        resolved: dict = {}
        for name, measure in measures.items():
            if measure not in available:
                raise ValueError(
                    f"Observation '{name}' sources network measure "
                    f"'{measure}', but the network provides "
                    f"{sorted(available) or 'no observational data'}. "
                    f"Ensure the network's companion file carries '{measure}'."
                )
            resolved[name] = available[measure]
        return resolved

    def bound_observations(self) -> dict:
        """The value of each observation a run binds from data rather than simulates, by name.

        The network's measures (:meth:`resolve_network_observations`) and, while a subject is active, that subject's dataset targets of the active session (:meth:`resolve_dataset_observations`) as arrays: what tvboptim's run hands its generated code as ``network_observations``.
        """
        bound = dict(self.resolve_network_observations())
        subject = getattr(self, "_active_subject", None)
        if subject:
            targets = self.resolve_dataset_observations(subject, getattr(self, "_active_session", None))
            bound.update({name: np.asarray(da.values) for name, da in targets.items()})
        return bound

    def connectome_observations(self) -> dict:
        """The dense connectome matrix each pipeline-less observation of ``network.weight`` or ``network.length`` names, by observation name.

        It is the matrix tvboptim embeds for the observation (:func:`tvbo.generate.backends.tvboptim.graph.collect_network_edge_arrays`). A ``network.edges.<label>`` source is one of the network's measures (:attr:`network_observation_measures`), which :meth:`bound_observations` binds as tvboptim's run binds it.

        Raises:
            ValueError: If the network has no matrix by the label an observation names.
        """
        measures = self.network_observation_measures
        matrices = {}
        for name, obs in keyed_items(self.observations, "observations"):
            if name in measures or getattr(obs, "pipeline", None):
                continue
            sources = [str(getattr(s, "name", None) or s) for s in as_list(getattr(obs, "source", None))]
            label = next((edge_label(s) for s in sources if s.startswith("network.") and edge_label(s)), None)
            if label is None:
                continue
            matrix = self.network.matrix(label, format="dense") if self.network is not None else None
            if matrix is None:
                raise ValueError(
                    f"The observation {name!r} reads the network's {label!r} matrix, which the network does not have."
                )
            matrices[str(name)] = np.asarray(matrix)
        return matrices
