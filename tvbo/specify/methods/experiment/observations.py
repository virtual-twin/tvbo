"""The observations an experiment reads from its network, its datasets and its model."""

from __future__ import annotations

import numpy as np

from tvbo.specify.elaboration.connections import edge_label
from tvbo.specify.records import as_list, keyed_items


class Observations:
    """The observations an experiment reads from its network, its datasets and its model."""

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
