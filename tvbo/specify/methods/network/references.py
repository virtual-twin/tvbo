"""The layers and arguments a network reads from a run, an analysis or a cohort, bound to one run at a time."""

from typing import TYPE_CHECKING

import numpy as np

from tvbo.specify.methods.network.names import _array_key
from tvbo.specify.records import keyed_items

if TYPE_CHECKING:
    from tvbo.specify.datamodel import Network


class References:
    """The layers and arguments a network reads from a run, an analysis or a cohort, bound to one run at a time."""

    def _read_sourced_layers(self, names) -> None:
        """Make resident each layer among *names* that an edge declares with ``used:``, on the first read of that layer.

        Per layer and on demand, so reading a layer the companion holds asks nothing of a layer that needs the run's subject, and reading the sourced one before a subject is bound raises there instead of returning a stand-in.
        """
        resident = self._resident()
        wanted = {str(name).lower() for name in names}
        for edge in self.edges or []:
            label = str(getattr(edge, "label", "") or "")
            key = _array_key(label) if label else None
            if key is None or key in resident or getattr(edge, "used", None) is None or label.lower() not in wanted:
                continue
            resident[key] = self._sourced(edge.used, f"edge {label!r}")
            self._sourced_keys().add(key)

    def _sourced_keys(self) -> set:
        """The resident keys a ``used:`` edge filled, which a new :meth:`bind_references` drops."""
        try:
            return object.__getattribute__(self, "_sourced_array_keys")
        except AttributeError:
            object.__setattr__(self, "_sourced_array_keys", set())
            return object.__getattribute__(self, "_sourced_array_keys")

    def bind_references(self, *, subject=None, session=None, datasets=None, results_root=None, source_dir=None) -> "Network":
        """State what this network's ``used:`` references resolve against, and drop what an earlier binding read.

        A layer or a transform argument declared with ``used:`` names a cohort, an analysis or an experiment, and none of those can be found from the network alone: *datasets* are the study's (where a ``cohort`` is declared), *subject* is the run's own (the cohort member whose file a layer reads) and *session* the session of that subject it runs, *results_root* is where analysis and experiment containers lie, and *source_dir* resolves a relative ``bids_root``. Unset, the results directory is the one the study layout gives the study this network was loaded from. Binding a different subject re-reads every sourced layer, and recomputes every ``producer:`` layer since a producer may read one, so one network spec serves a whole cohort. Returns ``self``.
        """
        object.__setattr__(
            self,
            "_reference_binding",
            {
                "subject": subject,
                "session": session,
                "datasets": datasets,
                "results_root": results_root,
                "source_dir": source_dir,
            },
        )
        object.__setattr__(self, "_reference_cache", {})
        resident = self._resident()
        produced = {_array_key(str(e.label)) for e in self.edges or [] if getattr(e, "producer", None) is not None and e.label}
        for key in self._sourced_keys() | produced:
            resident.pop(key, None)
        self._sourced_keys().clear()
        object.__setattr__(self, "_producers_resolved", False)
        return self

    def _binding(self) -> dict:
        """What :meth:`bind_references` last named, or nothing."""
        try:
            return object.__getattribute__(self, "_reference_binding")
        except AttributeError:
            return {}

    def reference_results_root(self, source_dir=None):
        """Where an ``analysis`` or ``experiment`` reference of this network finds its container (:func:`tvbo.specify.sources.dataref.reference_results_root`): the bound results directory, else that of the study under *source_dir*, by default the bound one, else the one this network was loaded from."""
        from tvbo.specify.sources.dataref import reference_results_root

        binding = self._binding()
        return reference_results_root(
            binding.get("results_root"), source_dir or binding.get("source_dir") or getattr(self, "_source_dir", None)
        )

    def _sourced(self, ref, what: str):
        """The array a ``used:`` reference names, on this network's own nodes by name unless it asks for its stored order (:func:`tvbo.specify.sources.dataref.on_node_order`).

        *what* names the declaring layer or argument in an error. A cohort reference with no bound subject is the whole cohort, which is not a network layer, so it raises rather than handing a stack of connectomes to something expecting one.
        """
        from tvbo.specify.sources import dataref

        try:
            cache = object.__getattribute__(self, "_reference_cache")
        except AttributeError:
            cache = {}
            object.__setattr__(self, "_reference_cache", cache)
        held = cache.get(id(ref))
        if held is not None and held[0] is ref:  # an entry holds its reference, so a recycled id never answers for another
            return held[1]
        binding = self._binding()
        whole_cohort = (
            f"network {what} reads cohort {getattr(ref, 'cohort', None)!r} with no subject bound, which is every member's array at once. "
            "A network holds one subject's: run it per subject, or call `bind_references(subject=...)`."
        )
        from tvbo.specify.sources.cohort import find_cohort, follows_run

        if follows_run(ref) and binding.get("subject") is None:
            find_cohort(binding.get("datasets"), ref.cohort)  # an undeclared cohort is the error to report first
            raise ValueError(whole_cohort)  # before the read, which would open every member's file
        source_dir = binding.get("source_dir") or getattr(self, "_source_dir", None)
        da = dataref.resolve_dataref(
            ref,
            results_root=self.reference_results_root(),
            subject=binding.get("subject"),
            session=binding.get("session"),
            datasets=binding.get("datasets"),
            source_dir=source_dir,
            node_order=self.node_order,
        )
        if "subject" in getattr(da, "dims", ()):
            raise ValueError(whole_cohort)
        n = len(self.nodes or [])
        shape = tuple(da.shape)
        if n and any(size != n for size in shape):
            selected = getattr(self, "_selected_from", None)
            kept = f" (the {n} its `node_selection` keeps of {selected[1]})" if selected is not None else ""
            raise ValueError(
                f"network {what}: the referenced array has shape {shape} for a network of {n} nodes{kept}. "
                "An array whose axes carry the names of this network's nodes is laid out on them by name, unless its reference declares `reconcile: none`."
            )
        cache[id(ref)] = (ref, np.asarray(da.values))
        return cache[id(ref)][1]

    @staticmethod
    def _sourced_arguments(func) -> dict:
        """The arguments of the transform *func* declared with ``used:``, as ``{argument name: Argument}``."""
        return {
            str(key): arg
            for key, arg in keyed_items(getattr(func, "arguments", None), "arguments")
            if getattr(arg, "used", None) is not None
        }

    def sources_layer(self, name: str) -> bool:
        """Whether the layer *name* is read through a ``used:`` reference, so it has no values until :meth:`bind_references` names the run."""
        names = self._layer_names(name)
        return any(
            str(getattr(edge, "label", "") or "").lower() in names and getattr(edge, "used", None) is not None
            for edge in self.edges or []
        )

    def reads_references(self, name: str) -> bool:
        """Whether the values of the layer *name* depend on a ``used:`` reference: the layer is read through one (:meth:`sources_layer`), or a transform on it takes an argument through one (:meth:`sourced_transform_arguments`). Either way they cannot be computed until :meth:`bind_references` names the run."""
        return self.sources_layer(name) or bool(self.sourced_transform_arguments(name))

    def _own_references(self) -> list:
        """The ``used:`` references this network declares: its layers' in edge order, then its transform arguments'."""
        refs = [edge.used for edge in self.edges or [] if getattr(edge, "used", None) is not None]
        return refs + [arg.used for t in self.transforms or [] for arg in self._sourced_arguments(t).values()]

    def declared_references(self) -> list:
        """Every ``used:`` reference of this network: its own (:meth:`_own_references`), each followed by those a ``sel`` of it reads its labels from (:func:`tvbo.specify.sources.dataref.with_label_references`)."""
        from tvbo.specify.sources.dataref import with_label_references

        return with_label_references(self._own_references())

    def declares_references(self) -> bool:
        """Whether a layer or a transform argument of this network is declared with ``used:``, so reading it needs :meth:`bind_references` first."""
        return bool(self._own_references())

    def unread_sourced_layers(self) -> list[str]:
        """The layers declared with ``used:`` that the current binding has not read: a companion saved now holds no values for them, so a copy of this network that points at it must keep their references."""
        read = self._sourced_keys()
        return [
            str(edge.label)
            for edge in self.edges or []
            if getattr(edge, "used", None) is not None
            and getattr(edge, "label", None)
            and _array_key(str(edge.label)) not in read
        ]

    def _referenced(self, where: str) -> list[str]:
        """The distinct names the ``used:`` references of this network give for *where* (``cohort``, ``analysis``), in declaration order."""
        return list(dict.fromkeys(str(name) for ref in self.declared_references() if (name := getattr(ref, where, None))))

    def per_subject_cohorts(self) -> list[str]:
        """The cohorts a layer or a transform argument of this network reads the running subject's own member of (:func:`tvbo.specify.sources.cohort.follows_run`): a run needs a subject that belongs to each. A reference pinned to a named member needs none."""
        from tvbo.specify.sources.cohort import follows_run

        return list(dict.fromkeys(str(ref.cohort) for ref in self.declared_references() if follows_run(ref)))

    def referenced_analyses(self) -> list[str]:
        """The analyses whose containers a layer or a transform argument of this network reads, so a run needs them under :meth:`reference_results_root`."""
        return self._referenced("analysis")
