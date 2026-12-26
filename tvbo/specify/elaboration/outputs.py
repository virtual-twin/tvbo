"""The names a run's outputs are stored under, one list for every reader and writer."""

from __future__ import annotations

import re

RESULT_SECTIONS = {
    "integration": "integration",
    "exploration": "explorations",
    "algorithm": "algorithms",
    "optimization": "optimizations",
    "continuation": "continuations",
    "inference": "inferences",
}
"""Each section of a run's result, from its singular spelling to its plural one.

The singular is how :meth:`ExperimentResult.save` names a section in a variable's path (``optimization__…``) and an alias :class:`ExperimentResult` answers to; the plural is the :class:`SimulationExperiment` slot a recipe declares the section under (``optimizations:``) and the attribute :class:`ExperimentResult` holds it in.
"""


_SEGMENT_SLOTS = {**RESULT_SECTIONS, "observation": "observations"}
"""Every structural path segment under the recipe slot it restores to: the result sections, and ``observation``, which is structure without being a section of its own (observations hang off the run and off each fit)."""


PART_NAMES = frozenset({*_SEGMENT_SLOTS, "estimate", "timing", "spikes", "synapse", "event", "population", "axis_points"})
"""The first segment of each name :meth:`ExperimentResult.save` writes a part's outputs under: the result sections and ``observation``, and ``estimate``, ``timing``, ``spikes``, ``synapse``, ``event``, ``population`` and an exploration's ``axis_points``. An exploration's name is the first segment of its outputs (``<exploration>__results``), so it may take none of these (`tvbo.specify.methods.experiment.SimulationExperiment.settle`)."""


AXIS_NAMES = frozenset(
    {
        *("time", "variable", "node", "node_i", "node_j", "mode", "point", "trial", "spike", "syntime"),
        *("evaluation", "part", "device", "step", "iteration", "stage", "start", "repetition", "draw", "chain", "generation"),
    }
)
"""Every axis :meth:`ExperimentResult.save` lays an output on. An exploration may take none of them as its name, since the container's tree (`tvbo.run.results.io.result_tree`) reads an exploration's outputs as a group of that name, which a coordinate of the same name would meet."""


WRITTEN_NAMES = (
    PART_NAMES
    | AXIS_NAMES
    | {
        *("results", "hypervolume", "trajectory"),
        *("history", "last_window", "selected_iteration", "selected_value", "stopped_at"),
    }
)
"""Every name :meth:`ExperimentResult.save` writes on its own account where an observation's key also lands: the first segments (:data:`PART_NAMES`) and the bare variables (an exploration's ``results`` and a search's ``hypervolume``) at the top of the container, where a sweep stores each observation under its bare key; ``trajectory`` beside the observations under ``integration``; ``results`` and ``axis_points`` beside them under an exploration; ``history``, ``last_window``, ``selected_iteration``, ``selected_value`` and ``stopped_at`` beside an algorithm's post-tuning observations; and every axis the outputs lie on (:data:`AXIS_NAMES`). An observation may not be keyed by one of them (`tvbo.specify.methods.experiment.SimulationExperiment.settle`)."""


def container_name(name) -> str:
    """*name* as :meth:`ExperimentResult.save` spells it in a container: every character other than a letter, a digit or ``._-`` becomes ``_``, and runs of ``_`` collapse, so a name cannot hold the separator (:data:`SEPARATOR`), which would read back as a group nothing declared (``peak freq (Hz)`` becomes ``peak_freq_Hz_``)."""
    return re.sub(r"_+", "_", "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(name)))


def placeholder_dims(name: str, n: int) -> tuple[str, ...]:
    """The placeholder axis names of *n* axes of *name* that no declaration names, ``<name>_d<i>``, as :data:`_PLACEHOLDER_AXIS` recognises them."""
    return tuple(f"{name}_d{i}" for i in range(n))
