"""What a specification means, computed once and apart from any backend.

A record is canonical when it is constructed: the author's words in one spelling. The modules here hold what follows from the words: `elaborate` states what the record leaves implicit, in a new record, `integration` names the integration methods and writes out what the backend that integrates a record takes in no other form, `features` names the capabilities an experiment needs of whatever runs it and holds a backend to them, and `values`, `connections` and `noise` read one topic of a record each.
"""
