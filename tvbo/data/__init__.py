# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2


"""Data Module.

Access and manage TVB-O data.
"""

_LAZY_FROM_TYPES = (
    "SimulationResult",
    "AlgorithmResult",
    "OptimizationResult",
    "ExplorationResult",
    "reassemble_shards",
)

__all__ = list(_LAZY_FROM_TYPES)


def __getattr__(name):
    if name in _LAZY_FROM_TYPES:
        from tvbo.run.results import types

        value = getattr(types, name)
        globals()[name] = value  # cache: later access resolves as a normal global
        return value
    raise AttributeError(f"module 'tvbo.data' has no attribute {name!r}")
