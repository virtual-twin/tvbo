<%doc>
Python Source of a Document
===========================

The Python that builds a record from its YAML document. `tvbo/generate/printing/python_source.py` resolves the record into one constructor expression; the result is laid out by the shared Python formatter, so this template states only what the code is.

Context Variables:
- expression: the record's constructor call, written flat
- classes: every class the expression calls, sorted
- variable: the name the record is bound to
</%doc>\
from tvbo.specify.datamodel import ${", ".join(classes)}

${variable} = ${expression}
