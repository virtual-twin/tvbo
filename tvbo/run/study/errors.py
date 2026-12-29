"""What a run refuses, and what ends one of its cells."""

from __future__ import annotations


class StudyRunError(RuntimeError):
    """A run refused its input or could not finish, for the reason its message gives.

    Raised only where that message is the whole story, so it is addressed to the person who asked for the run rather than to a traceback reader.
    """


CELL_ERRORS = (StudyRunError, ValueError, LookupError, OSError)
"""What pinning a cell (:func:`apply_axis_pins`), and building what its pins set, raises where the cell cannot be built."""
