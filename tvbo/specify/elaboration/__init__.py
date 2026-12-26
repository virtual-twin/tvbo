"""What a specification means, computed once and apart from any backend.

A record is canonical when it is constructed: the author's words in one spelling. This package holds what follows from the words: `elaborate` states what the record leaves implicit, in a new record, `as_integrated` writes out what the backend that integrates it takes in no other form, `features` names the capabilities an experiment needs of whatever runs it, and `refuse_unsupported` holds a backend to them.
"""

from tvbo.specify.elaboration.elaborate import DeviatingCouplingWarning, elaborate
from tvbo.specify.elaboration.features import features, refuse_unsupported
from tvbo.specify.elaboration.integrated import as_integrated

__all__ = ["DeviatingCouplingWarning", "as_integrated", "elaborate", "features", "refuse_unsupported"]
