"""A network drawn anew for every trial, and the seed each draw takes."""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from tvbo.specify.elaboration.connections import transform_target
from tvbo.specify.methods._runtime import datamodel_module
from tvbo.specify.methods.network.names import is_length_name
from tvbo.specify.methods.network.nodes import same_node_data
from tvbo.specify.records import keyed_items, normalize_params

_RANDOM_SEED: ContextVar[int | None] = ContextVar("tvbo_network_random_seed", default=None)


TRIAL: ContextVar[int | None] = ContextVar("tvbo_network_trial", default=None)


@contextmanager
def drawing_from(seed: int | None):
    """Within the block, a network that keeps a random subset of its source's nodes draws it from *seed*, the ``execution.random_seed`` of the experiment building it. ``None`` states nothing, so the block sees whatever an enclosing one stated."""
    if seed is None:
        yield
        return
    token = _RANDOM_SEED.set(int(seed))
    try:
        yield
    finally:
        _RANDOM_SEED.reset(token)


def random_seed() -> int:
    """The seed a network's random subset is drawn from: the one :func:`drawing_from` states, else the ``random_seed`` an experiment's ``execution`` defaults to."""
    seed = _RANDOM_SEED.get()
    return datamodel_module().ExecutionConfig.model_fields["random_seed"].default if seed is None else seed


def realised_per_trial(network) -> bool:
    """Whether *network* is built anew for each trial of an ``n_trials`` ensemble (``realisation: trial``)."""
    return "trial" in str(getattr(network, "realisation", None) or "")


def trial_seed(seed: int, trial: int) -> int:
    """The seed a seeded part of a network realised per trial is called with for trial *trial*: numpy's `SeedSequence` of the declared *seed* and the trial index, a 32-bit integer that depends on that pair alone, never on the other trials or the order they run in."""
    return int(np.random.SeedSequence([int(seed), int(trial)]).generate_state(1)[0])


@contextmanager
def _realising(trial: int):
    """Within the block, a network realised per trial builds the realisation of trial *trial*."""
    token = TRIAL.set(int(trial))
    try:
        yield
    finally:
        TRIAL.reset(token)


def realised_trial(network) -> int | None:
    """The trial whose realisation *network* builds: the one :func:`_realising` names, else trial 0, which the base run integrates and a result freezes beside it; None on a network built once per run."""
    return (TRIAL.get() or 0) if realised_per_trial(network) else None


class Trials:
    """The realisations of a network that is drawn anew for every trial."""

    def trial_realisations(self, n_trials: int) -> dict[str, np.ndarray | None]:
        """The weights and tract lengths of this network as realised for each trial ``0 .. n_trials - 1``, stacked on a leading trial axis, as an exploration hands them to its trials.

        Each realisation is this network resolved again within :func:`_realising`, so its generator and its seeded transforms run as the network's own build runs them, each with the seed :func:`trial_seed` derives from its declared one and the trial. Outside that block the network is trial 0's realisation, and it is resolved once more afterwards to be that again. ``weights`` holds the matrix the graph integrates, transforms applied. ``lengths`` is ``None`` when every realisation keeps trial 0's tract lengths, so a stack that would repeat one matrix is not held.

        Raises:
            ValueError: The network is built once per run; nothing in it is seeded, so every trial would integrate one network; or a realisation changes a node's label, position or parameters, which every trial shares.
        """
        if not realised_per_trial(self):
            raise ValueError("The network is built once per run; declare `realisation: trial` to build it for each trial.")
        if not self._trial_seeded_parts():
            raise ValueError(
                "network.realisation: trial, but the network has no seeded part to build again for each trial (a graph_generator with a `seed`, or a callable transform with a `seed` argument), so every trial would integrate one network. Declare the seed, or drop `realisation: trial`."
            )
        source_dir = getattr(self, "_source_dir", None)
        nodes = self._node_record()
        weights, lengths = [], []
        try:
            for trial in range(n_trials):
                with _realising(trial):
                    self.invalidate_resolution()
                    self._resolve(source_dir=source_dir)
                    record = self._node_record()
                    if record != nodes and not same_node_data(record, nodes):
                        changed = next(
                            (new[0] for new, old in zip(record, nodes, strict=False) if not same_node_data(new, old)),
                            "the node count",
                        )
                        raise ValueError(
                            f"network.realisation: trial: the realisation of trial {trial} changes the node data of {changed!r}, which every trial shares with trial 0; a realisation per trial varies the weights and tract lengths only. Make the node labels, positions and parameters independent of the seed."
                        )
                    weights.append(np.asarray(self.matrix("weight", format="dense"), dtype=float))
                    lengths.append(self.matrix("length", format="dense"))
        finally:
            self.invalidate_resolution()
            self._resolve(source_dir=source_dir)
        varied = lengths[0] is not None and any(not np.array_equal(np.asarray(m), np.asarray(lengths[0])) for m in lengths[1:])
        return {
            "weights": np.stack(weights),
            "lengths": np.stack([np.asarray(m, dtype=float) for m in lengths]) if varied else None,
        }

    def varies_per_trial(self, name: str) -> bool:
        """Whether ``network.<name>`` can differ between the trials of an ensemble: on a network realised per trial, its weights and tract lengths under any name a matrix answers to (``weight``, ``edges.length``), and the in-strength the weights give. Its node data is the same in every trial (:meth:`trial_realisations`)."""
        if not realised_per_trial(self):
            return False
        label = str(name).removeprefix("edges.")
        return label == "instrength" or label.lower() in self._matrix_names("weight") or is_length_name(label)

    def _trial_seeded_parts(self) -> list[str]:
        """What a realisation per trial builds again, by name: the graph generator when it declares a seed, and each callable transform with a ``seed`` argument."""
        gg = getattr(self, "graph_generator", None)
        declared = normalize_params(getattr(gg, "parameters", None)) if gg is not None else {}
        seeded = (
            ["graph_generator"]
            if gg is not None
            and (getattr(gg, "seed", None) is not None or getattr(declared.get("seed"), "value", None) is not None)
            else []
        )
        return seeded + [
            f"transform {transform_target(t)!r}"
            for t in self.transforms or []
            if getattr(t, "callable", None) is not None
            and "seed" in {str(n) for n, _ in keyed_items(t.arguments, "arguments")}
        ]
