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

_SWEPT_DRAWS = re.compile(r"random_seed$|(^|\.)noise\.|(^|\.)nsig$")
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
    analyses = {analysis_name(a): a for a in study_analyses(study)}
    experiments = {str(e.id): e for e in as_list(study.experiments)}
    source_file = getattr(study, "_source_file", None)
    pending, read, drawn, untold = with_label_references([ref]), set(), False, False
    while pending:
        ref = pending.pop()
        if of_another_study(ref, source_file):
            untold = True
            continue
        kind, _, scoped = iri_scope(ref.iri)
        name = str(ref.analysis or (scoped if kind == "ana" else ""))
        output, experiment = str(ref.output or ""), reference_experiment(ref, source_file)
        if output.startswith("timing__") or output.endswith("__wall_time"):
            return "machine"
        if output.startswith("dynamics.") or (name, output, experiment) in read:
            continue
        read.add((name, output, experiment))
        if name in analyses:
            parts, refs = output_sources(analyses[name], output, study.targets)
        elif experiment in experiments:
            parts = [experiments[experiment]]
            refs = parts[0].declared_references()
        else:
            continue
        pending += refs
        drawn = drawn or _draws(parts)
    return "draws" if drawn else "" if untold else "nothing"
