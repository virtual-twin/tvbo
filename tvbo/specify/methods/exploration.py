"""How an exploration axis and an analysis's axis read the values they list.

Attached to the generated classes by name (``ExplorationAxisBehaviour`` -> ``ExplorationAxis``, ``AnalysisExplorationAxisBehaviour`` -> ``AnalysisExplorationAxis``).
"""

import numbers

from pydantic import field_validator


class ExplorationAxisBehaviour:
    """Each number an axis lists read as a float, on construction and on assignment."""

    @field_validator("explored_values")
    @classmethod
    def _numbers_as_floats(cls, values):
        """Each number in *values* as a float, as a sweep sets it and a whole-run cell's slot coerces it, so ``[0, 3]`` and ``[0.0, 3.0]`` are one axis; a boolean, a string or a mapping a whole-run exploration sets is kept as written."""
        if values is None:
            return None
        return [float(v) if isinstance(v, numbers.Real) and not isinstance(v, bool) else v for v in values]


class AnalysisExplorationAxisBehaviour:
    """Each value an analysis's axis lists kept as written."""

    @field_validator("explored_values")
    @classmethod
    def _numbers_as_floats(cls, values):
        """*values* as written, overriding the experiment axis's reading as floats: whether a cell hands an argument an int or a float follows from what the argument declares and from whether every value the axis lists is an integer (:mod:`tvbo.run.analysis.analysis_io`)."""
        return values
