"""The sweep axes the workflow planner tells apart, and the backend an experiment runs on.

What each backend can do is declared on the record of its tool (`tvbo.specify.datamodel.Backend`): `Backend.can_vectorize` decides which sweep axes stay inside one backend invocation (vmap, EnsembleProblem, batched solve) and which a workflow engine fans out as separate tasks, and `tvbo run --shard` slices only the axes a backend vectorises.
"""

from __future__ import annotations


def effective_backend(experiment, requested: str | None = None) -> str:
    """The backend that runs *experiment*: *requested* when given, else its declared ``execution.backend``, else ``tvboptim``.

    An explicit ``--backend`` wins for the whole run; otherwise each experiment self-selects (a spiking network declares ``brian2``), so one study can mix a mean-field sweep and a spiking column and run each on the right engine.
    """
    return requested or getattr(getattr(experiment, "execution", None), "backend", None) or "tvboptim"


def axis_kind_of(parameter_path: str) -> str:
    """Classify an exploration axis by its dotted parameter path.

    Examples:
        >>> axis_kind_of("ReducedWongWang.G")
        'parameters'
        >>> axis_kind_of("integrator.noise_seed")
        'noise_seed'
        >>> axis_kind_of("initial_conditions.x")
        'initial_conditions'
        >>> axis_kind_of("sample.subject_id")
        'subjects'
    """
    p = parameter_path.lower()
    if "noise_seed" in p or p.endswith(".seed"):
        return "noise_seed"
    if "initial_condition" in p or p.startswith("initial_conditions"):
        return "initial_conditions"
    if "subject" in p or "sample" in p:
        return "subjects"
    return "parameters"
