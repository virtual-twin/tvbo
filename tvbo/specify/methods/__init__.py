"""Hand-written behaviour attached to the generated model classes.

Each module here holds one class's user-facing helpers as a plain mixin. ``hatch_build`` discovers them by name — ``EventMethods`` attaches to ``Event`` — and makes each a base of the generated class, so the helpers are present on every object however it was built: loaded from a document, validated from a mapping, or constructed by hand. Adding behaviour to a class is creating a file here; there is nothing to register.

A module here holds only what is reached as an attribute of its class, and the private helpers of that. Nothing but the generated datamodel and this package imports from it, so a function another module needs belongs in :mod:`tvbo.specify.elaboration`, :mod:`tvbo.specify.sources` or :mod:`tvbo.specify.records`, by what it does.

The mapping lives in the mixin's name rather than in the schema on purpose. The schema is language-neutral and is what the OWL export is generated from, so a Python import path there would state one language's mechanism as if it were a fact about the model.

A mixin may hook construction. A ``mode="before"`` ``model_validator`` sees the mapping as it was passed, before the dialect folds and before any default applies, so it is where a spelling the schema does not declare is rewritten into slots; ``model_post_init`` runs once the record is validated, on every construction path, and is where work on the built record goes (it must forward to ``super()``). Neither may import :mod:`tvbo.specify.datamodel` at module scope; see below.

Three rules keep this working:

* A mixin is a plain class, never a ``BaseModel`` subclass. Two models in the bases would merge their ``model_config``, letting a mixin silently change validation for the class it is attached to.
* A mixin must not import :mod:`tvbo.specify.datamodel` at module scope. The generated modules import these, so a module-scope import back into them is a cycle; import inside the method that needs it.
* A mixin's name must end in ``Methods`` and its stem must name a class the schema defines, or the build fails — otherwise it would attach to nothing, silently.

One mixin attaches by a schema rule instead of by its name: :class:`IriEnrichable`, which ``hatch_build`` gives to every class the schema declares an ``iri`` on. It lives in :mod:`tvbo.specify.methods._enrich`, under a leading underscore, because the name rule above would otherwise look for a class called ``Enrich``. A behaviour mixin may refine what it provides — ``DynamicsMethods._from_ontology`` is how a model reaches the ontology — and reach the generic implementation through ``super()``, since behaviour is listed first.
"""
