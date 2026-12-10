"""What a specification means, computed once and apart from any backend.

A record is canonical when it is constructed: the author's words in one spelling. This package holds what follows from the words: `elaborate` states what the record leaves implicit, in a new record, `plan` derives from that record the values of one run, one frozen part per concern, `features` names the capabilities an experiment needs of whatever runs it, and `refuse_unsupported` holds a backend to them.
"""

from tvbo.semantics.elaborate import elaborate
from tvbo.semantics.features import features, refuse_unsupported
from tvbo.semantics.plan import Plan, plan

__all__ = ["Plan", "elaborate", "features", "plan", "refuse_unsupported"]
