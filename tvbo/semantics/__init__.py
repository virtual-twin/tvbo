"""What a specification means, computed once and apart from any backend.

A record is canonical when it is constructed: the author's words in one spelling. This package holds what follows from the words: `elaborate` states what the record leaves implicit, in a new record, `features` names the capabilities an experiment needs of whatever runs it, and `refuse_unsupported` holds a backend to them.
"""

from tvbo.semantics.elaborate import DeviatingCouplingWarning, elaborate
from tvbo.semantics.features import features, refuse_unsupported

__all__ = ["DeviatingCouplingWarning", "elaborate", "features", "refuse_unsupported"]
