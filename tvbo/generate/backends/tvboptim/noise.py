"""The noise a program integrates with."""

from pathlib import Path
from typing import Any

from tvbo.specify.elaboration.noise import noise_processes


def one_noise_sigma(driven: dict) -> float:
    """The one sigma at which tvboptim's `AdditiveNoise` drives every state of *driven* (state name to positive amplitude); ``0.0`` when it is empty.

    Raises:
        ValueError: *driven* holds different amplitudes, which one sigma cannot carry without losing the declared ratio between them.
    """
    if len(set(driven.values())) > 1:
        raise ValueError(
            f"The noise drives {driven} at different amplitudes, and tvboptim's AdditiveNoise takes one sigma for every state it drives. "
            "Declare one sigma shared by the driven state variables."
        )
    return next(iter(driven.values()), 0.0)


_SEED_RANGE = 2**32


def refuse_seed_outside_key_range(seed: Any, where: str) -> None:
    """Raise where *seed*, which the generated module casts to the 32-bit unsigned integer that keys its PRNG, does not fit in one; *where* names the declaration for the message."""
    if not 0 <= int(seed) < _SEED_RANGE:
        raise ValueError(
            f"{where} = {seed} is outside 0 to {_SEED_RANGE - 1}: the generated module keys its draws with the seed as a 32-bit unsigned integer, which cannot hold it. Declare a seed in that range."
        )


def get_noise_covariance(model: Any, experiment: Any = None) -> dict[str, Any] | None:
    """The covariance declared for the noise on a model (`tvbo.specify.elaboration.noise.noise_processes`), ready for the solver template to emit.

    Mirrors the provenance rule every other array-valued quantity follows: a literal binds inline, while a sourced or produced matrix (the usual case — a projection operator, a connectome-derived structure) is materialised codegen-time to a content-addressed artifact and emitted as a lazy ``(file, key)`` the generated module reads at run time, so a large operator never enters the generated source.

    Every noisy state variable must agree: one Wiener increment is drawn per step for all of them, so two different covariances cannot both be imposed on it.

    Args:
        model: Dynamics instance with ``.state_variables``.
        experiment: The declaring experiment, used to ground a relative source path and to resolve a producer's arguments. Without it a lazy covariance stays deferred, so calling this as a cheap predicate has no side effects.

    Returns:
        ``{"axis": str, "value": [[...]] | None, "lazy": (path, key) | None}``, or None when no covariance is declared.
    """
    import numpy as np

    from tvbo.specify.sources import param_io

    src_file = getattr(experiment, "_source_file", None) if experiment is not None else None
    src_dir = Path(src_file).parent if src_file else None

    found = None
    for sv_name, noise in noise_processes(model, getattr(getattr(experiment, "integration", None), "noise", None)).items():
        cov = noise.covariance
        if cov is None:
            continue
        axis = getattr(noise, "correlated_over", None)
        if axis is None:
            raise ValueError(
                f"state variable {sv_name!r}: `noise.covariance` is set but "
                f"`noise.correlated_over` is not. A covariance without a named axis "
                f"does not identify a process; set it to `node` (or `state`)."
            )
        entry = {"axis": str(axis), "value": None, "lazy": None}
        if param_io.is_lazy(cov):
            if experiment is not None:
                path, key = param_io.materialise(cov, source_dir=src_dir, context=experiment)
                entry["lazy"] = (str(path), key)
        else:
            entry["value"] = np.asarray(param_io.resolve(cov, source_dir=src_dir, context=experiment), dtype=float).tolist()
        if found is None:
            found = (entry, sv_name)
        elif found[0] != entry:
            raise ValueError(
                f"state variables {found[1]!r} and {sv_name!r} declare different "
                f"correlated noise; one Wiener increment is shared across all noisy "
                f"states, so they must declare the same covariance and axis."
            )
    return found[0] if found else None
