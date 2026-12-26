#
# Module: behaviour/_runtime.py
#
# Author: Leon Martin
# Copyright © 2024 Charité Universitätsmedizin Berlin.
# Licensed under the EUPL-1.2
#
"""The bases a behaviour builds on without attaching to anything by name: the generated datamodel reached lazily, the YAML constructors every document class shares, the curated-database and the platform lookups of the classes that are filed or served, `render` and `report`, and the edited copy of a record."""

from __future__ import annotations

import os
from typing import ClassVar


def datamodel_module():
    """The generated datamodel, imported when first needed: the generated module imports the behaviour modules, so none of them can import it at module scope."""
    from tvbo.specify import datamodel

    return datamodel


def fill_unstated(mine, theirs, slots) -> None:
    """Give the record *mine* each of *slots* it does not state from *theirs*, a record of the same class; a keyed collection (``parameters``, ``events``) gains the keys it lacks.

    A record states the slots in its ``model_fields_set``, so a slot written at its default still wins. A slot filled here is left out of that set, as nobody wrote it, so the next fill sets it again.
    """
    for slot in slots:
        own, other = getattr(mine, slot), getattr(theirs, slot)
        if isinstance(own, dict) and isinstance(other, dict):
            for key, value in other.items():
                own.setdefault(key, value)
        elif slot not in mine.model_fields_set:
            setattr(mine, slot, other)
            mine.__pydantic_fields_set__.discard(slot)


class Rendered:
    """`render` and `report`, what every record is written out by. Not a behaviour itself but a base, so it attaches to nothing by name."""

    def render(self, format: str = "yaml", **options) -> str:
        """This record written in *format*: YAML, a report, or the program or code of a tool.

        An experiment is rendered elaborated, so the program states what every backend runs, in the formats of the registry (`tvbo.generate.formats`). A model, a coupling, a stimulus, an observation or a function is written as code of its own (`tvbo.generate.parts.PARTS`).

        Args:
            format: The key of the format, or an alias of it.
            **options: What the writer of that format takes.

        Raises:
            ValueError: This record is not written in *format*.
        """
        from tvbo.generate.formats import render

        return render(self, format, **options)

    def report(self, format: str = "markdown", outputfile: str | os.PathLike | None = None, **options) -> str:
        """This record as a report for a reader, in Markdown, also written to *outputfile* where one is given, as a PDF for the format ``pdf`` or a name ending in it.

        Args:
            format: ``markdown`` or ``pdf``.
            outputfile: Where to write it.
            **options: What the report of this class takes (`tvbo.report.document.records.REPORTS`).

        Raises:
            ValueError: This class has no report, or none that takes one of *options*, or *format* is neither.
        """
        from tvbo.report.document.records import record_report

        return record_report(self, format, outputfile, **options)


class YamlDocument(Rendered):
    """Construction from YAML — a file or a string — and serialisation back to it.

    Not a behaviour itself but a base for the behaviours of every class a YAML document describes, so it attaches to nothing by name. A class the curated database also files entries of takes `Catalogued` instead, which adds the database lookups; one it files nothing of stays here, so it offers no lookup that could only ever fail.
    """

    @classmethod
    def from_file(cls, path: str | os.PathLike):
        """Load one from a YAML file."""
        from tvbo.specify.sources import yaml_loader

        return yaml_loader.load(str(path), target_class=cls)

    @classmethod
    def from_string(cls, yaml_string: str):
        """Load one from a YAML string."""
        from tvbo.specify.sources import yaml_loader

        return yaml_loader.loads(yaml_string, target_class=cls)

    @classmethod
    def from_datamodel(cls, record):
        """A record of this class restating the slots *record* states, each as its own copy.

        The generated class is the class, so this is a copy through the constructor; a default *record* never stated is not restated, and a member is copied rather than shared, so the two records are edited apart.
        """
        import copy

        return cls(**{slot: copy.deepcopy(getattr(record, slot)) for slot in record.model_fields_set})

    def to_yaml(self, filepath: str | None = None):
        """Serialise this record to YAML.

        Args:
            filepath: Where to write the YAML; when omitted it is only returned.

        Returns:
            The written path when *filepath* is given, otherwise the YAML string.
        """
        from tvbo.specify.records import to_yaml as _to_yaml

        return _to_yaml(self, filepath)


class Catalogued(YamlDocument):
    """A `YamlDocument` the curated database files entries of: loading one by name and listing them.

    Only for a class the registry has a category for. The database category is the schema class the record is, read off the class by `schema_class_of` rather than typed into each behaviour, so a runtime subclass looks in the one directory the registry files that class under. A class whose entries are filed under another class's category names that category in `CATEGORY`.
    """

    CATEGORY: ClassVar[str | None] = None
    """The registry category this class's entries are filed under, when it is not the schema class itself."""

    @classmethod
    def _database_category(cls) -> str:
        """The registry category this class is looked up in: `CATEGORY`, else its schema class."""
        from tvbo.specify.methods._enrich import schema_class_of

        return cls.CATEGORY or schema_class_of(cls)

    @classmethod
    def from_db(cls, name: str):
        """Load the curated database entry *name*."""
        from tvbo.explore.database import resolve

        return cls.from_file(str(resolve(cls._database_category(), name)))

    @classmethod
    def list_db(cls) -> list[str]:
        """The names of this class's curated database entries."""
        from tvbo.explore.database import list_entries

        return list_entries(cls._database_category())


PLATFORM_URL = "https://tvbo.charite.de"
"""Where the tvbo platform answers."""


class Shared(Catalogued):
    """A `Catalogued` record the tvbo platform serves too. The collection it is served in is `COLLECTION`."""

    COLLECTION: ClassVar[str] = ""
    """The name of the platform's collection of this class."""

    @classmethod
    def from_platform(cls, name: str, base_url: str = PLATFORM_URL):
        """Load the record *name* the platform at *base_url* serves."""
        return cls.from_string(cls._requested(f"{name}/sidecar", base_url, format="yaml").text)

    @classmethod
    def list_platform(cls, base_url: str = PLATFORM_URL, **filters) -> list[dict]:
        """A summary of each record of this class the platform at *base_url* serves, those that match *filters*, such as ``system_type="continuous"``."""
        return cls._requested("", base_url, **filters).json()

    @classmethod
    def _requested(cls, path: str, base_url: str, **query):
        """The platform's answer to *query* at *path* of this class's collection."""
        import requests

        answer = requests.get(f"{base_url.rstrip('/')}/api/v1/{cls.COLLECTION}/{path}".rstrip("/"), params=query)
        answer.raise_for_status()
        return answer


class Copyable:
    """A deep copy of a record with some slots changed. Not a behaviour itself but a base for the records a caller copies and then edits, so it attaches to nothing by name."""

    def copy(self, **overrides):
        """A deep copy of this record, with each of *overrides* set on the copy.

        Errors are not swallowed; if a field can't be copied, an exception is raised.
        """
        import copy as _copy

        new_obj = _copy.deepcopy(self)
        for k, v in overrides.items():
            setattr(new_obj, k, v)
        return new_obj
