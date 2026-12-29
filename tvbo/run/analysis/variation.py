"""What a second run of a study's recipe changes in a number it reports: nothing, the random draws, or the machine it ran on."""

from __future__ import annotations

import re

from pydantic import BaseModel

from tvbo.run.analysis.declared import output_sources
from tvbo.specify.datamodel import Argument, DataRef, Distribution, Equation, Noise
from tvbo.specify.elaboration.analyses import analysis_name, study_analyses
from tvbo.specify.elaboration.noise import noise_sigma
from tvbo.specify.elaboration.references import of_another_study, reference_experiment
from tvbo.specify.equations.array_functions import ARRAY_FUNCTIONS
from tvbo.specify.equations.expression import called_names
from tvbo.specify.records import as_list
from tvbo.specify.sources.references import iri_scope
from tvbo.specify.sources.selection import with_label_references

_SWEPT_DRAWS = re.compile(r"seed$|(^|\.)noise(\.|$)|(^|\.)nsig$")
"""The parameter of an exploration axis whose sweep makes the runs random, whatever the base declares."""

_SAMPLERS = frozenset(name for name in ARRAY_FUNCTIONS if name.startswith("sample_"))
"""The functions of an equation that draw random numbers."""


def _draws(node) -> bool:
    """Whether the declaration *node* draws random numbers: a noise with an amplitude, stated or read from elsewhere, a distribution, a seed it sets or passes as an argument, an equation that calls a sampler (:data:`_SAMPLERS`), a sweep over the seed or over the amplitude of a noise, or a part of it that does. A reference only names draws made elsewhere."""
    if isinstance(node, Noise):
        amplitudes = (node.parameters or {}).values()
        return bool(noise_sigma(node)) or any(getattr(amplitude, "used", None) is not None for amplitude in amplitudes)
    if isinstance(node, BaseModel) and not isinstance(node, DataRef):
        written = {slot: getattr(node, slot) for slot in node.model_fields_set}
        seeded = any(written.get(slot) is not None for slot in ("random_seed", "seed"))
        return (
            isinstance(node, Distribution)
            or seeded
            or (isinstance(node, Equation) and not _SAMPLERS.isdisjoint(called_names(str(node.rhs or ""))))
            or _SWEPT_DRAWS.search(str(written.get("parameter"))) is not None
            or any(map(_draws, written.values()))
        )
    if isinstance(node, dict):
        return isinstance(node.get("seed"), Argument) or any(map(_draws, node.values()))
    return isinstance(node, list) and any(map(_draws, node))


def varies_with(study, ref) -> str:
    """What a second run of the study's recipe changes in the number *ref* reads (:data:`tvbo.run.analysis.replication.VARIES_WITH`), followed through the analyses and experiments it comes from, whose declared parameters (``dynamics.<name>``) are settings: ``machine`` where a recorded computing time is among them, else ``draws`` where one of them draws random numbers, else ``nothing``; empty where that cannot be told, because a source is of another study."""
    drawn = untold = False
    for kind, _, parts in traced(study, [ref]):
        if kind == "time":
            return "machine"
        untold = untold or kind == "foreign"
        drawn = drawn or (kind in ("analysis", "experiment") and _draws(parts))
    return "draws" if drawn else "" if untold else "nothing"


def _solved(experiment, output: str) -> bool:
    """Whether *output* of *experiment* is computed from the linearised model and the data of the network alone (:data:`tvbo.specify.elaboration.linear_response.LINEAR_RESPONSE_TYPES`), without a simulated trajectory and with nothing else drawn, so that a declared noise makes it no random number."""
    from tvbo.specify.elaboration.linear_response import LINEAR_RESPONSE_TYPES
    from tvbo.specify.elaboration.pipeline import observation_closure

    observations = {str(o.name): o for o in as_list(experiment.observations)}
    linearised = {name for name, o in observations.items() if o.analysis and str(o.analysis.type) in LINEAR_RESPONSE_TYPES}

    def settled(name: str) -> bool:
        if name in linearised:
            return True
        observation = observations[name]
        sources = [str(s) for s in as_list(observation.source)]
        simulated = name in sources or any(s not in observations and not s.startswith("network.") for s in sources)
        return observation.analysis is None and bool(sources) and not simulated and not _draws(observation)

    root, model = output.removeprefix("observation__"), experiment.dynamics
    if root not in observations:
        return root.startswith("network.") and not _draws([experiment.network])
    followed = {name: None if name in linearised else o for name, o in observations.items()}
    return all(map(settled, observation_closure(followed, [root]))) and not _draws(
        [experiment.network, experiment.coupling, getattr(model, "parameters", None)]
    )


def traced(study, refs):
    """What the numbers *refs* read are computed from, followed through the study's analyses and experiments: ``(kind, name, parts)`` for each source once, with *kind* ``time`` for a recorded computing time, ``foreign`` for a reference to another study, which is not followed, ``solved`` for an experiment whose output is no simulation (:func:`_solved`), and ``analysis`` or ``experiment`` with the parts of the recipe that compute it."""
    analyses = {analysis_name(a): a for a in study_analyses(study)}
    experiments = {str(e.id): e for e in as_list(study.experiments)}
    source_file = getattr(study, "_source_file", None)
    pending, read = with_label_references(list(refs)), set()
    while pending:
        ref = pending.pop()
        if of_another_study(ref, source_file):
            yield "foreign", "", []
            continue
        kind, _, scoped = iri_scope(ref.iri)
        name = str(ref.analysis or (scoped if kind == "ana" else ""))
        output, experiment = str(ref.output or ""), reference_experiment(ref, source_file)
        if output.startswith("timing__") or output.endswith("__wall_time"):
            yield "time", output, []
        if (name, output, experiment) in read:
            continue
        read.add((name, output, experiment))
        if name in analyses:
            parts, followed = output_sources(analyses[name], output, study.targets)
            yield "analysis", name, parts
        elif experiment in experiments:
            parts = [experiments[experiment]]
            followed = parts[0].declared_references()
            kind = "setting" if output.startswith("dynamics.") else "solved" if _solved(parts[0], output) else "experiment"
            yield kind, experiment, parts
            if output.startswith("dynamics."):
                continue
        else:
            continue
        pending += followed
