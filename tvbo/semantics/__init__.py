"""What a specification means, computed once and apart from any backend.

A record is canonical when it is constructed: the author's words in one spelling. This package holds what follows from the words: `elaborate` states what the record leaves implicit, in a new record, `as_integrated` writes out what the backend that integrates it takes in no other form, `features` names the capabilities an experiment needs of whatever runs it,, `refuse_unsupported` holds a backend to them and `refuse_unoffered_method` to the integration method it declares.
"""

from tvbo.semantics.elaborate import DeviatingCouplingWarning, elaborate
from tvbo.semantics.features import features, refuse_unoffered_method, refuse_unsupported
from tvbo.semantics.integrated import as_integrated

__all__ = [
    "DeviatingCouplingWarning",
    "as_integrated",
    "elaborate",
    "features",
    "refuse_unoffered_method",
    "refuse_unsupported",
]
