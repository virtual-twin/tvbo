# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""The bundled literature bibliography, keyed by citekey.

`tvbo/explore/database/references.bib` is the single source of bibliographic metadata, shared with the ontology generators (`scripts/ontology/_bib.py`).
"""

import re
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from tvbo.explore.database import DATABASE_ROOT

try:
    from pybtex.database import Person, parse_file
except ImportError:
    Person = parse_file = None  # pybtex is optional (docs extra)

PYBTEX_MISSING = "pybtex is required for bibliography support. Install it with: pip install tvbo[docs]"

BIB_FILE = DATABASE_ROOT / "references.bib"


@lru_cache(maxsize=1)
def load_bibliography():
    """Parse the bundled BibTeX literature database.

    Cached: the file ships with the package and cannot change within a process, while `get_citation` is called once per reference from inside template comprehensions — an eight-reference report re-read the same 45 KiB, 115-entry file eight times at ~30 ms each.

    Returns:
        The parsed `pybtex` bibliography for `tvbo/explore/database/references.bib`.

    Raises:
        ImportError: If the optional `pybtex` dependency is not installed.
    """
    if parse_file is None:
        raise ImportError(PYBTEX_MISSING)
    return parse_file(str(BIB_FILE))


_ET_AL_MARKERS = frozenset({"others", "et al.", "al."})


def _format_person(person) -> str:
    """One author as APA 7 writes it, `Last, F. M.`, with an initial for every given and middle name and `J.-P.` for a hyphenated one, using only the name parts the entry actually carries.

    BibTeX truncates an author list by ending it with `and others`, which pybtex parses as a person whose sole name is `others` and who has no first name; the same idiom appears in the wild as `et al.`. Taking a first initial unconditionally raised `IndexError` on every entry written that way.

    A surname particle is a name part in its own right: pybtex files `van der` under `prelast_names` and only `Pol` under `last_names`, so reading the latter alone cites a different person entirely.
    """
    last = " ".join([*person.prelast_names, *person.last_names]).strip()
    if last.strip("{}").lower() in _ET_AL_MARKERS:
        return "et al."
    initials = " ".join(filter(None, map(_initial, [*person.first_names, *person.middle_names])))
    return f"{last}, {initials}" if initials else last


def _initial(name: str) -> str:
    """A given name as its initial, `J.` for Jean and `J.-P.` for Jean-Paul; empty for a name that is only braces."""
    return "-".join(f"{part[0]}." for part in (piece.strip("{}") for piece in name.split("-")) if part)


def _format_authors(persons) -> str:
    """An APA 7 author list: `A`, `A, & B`, `A, B, & C`, with a trailing `et al.` absorbed."""
    names = [_format_person(p) for p in persons]
    if not names:
        return ""
    if names[-1] == "et al.":
        others = names[:-1]
        return f"{', '.join(others)} et al." if others else "et al."
    if len(names) == 1:
        return names[0]
    return f"{', '.join(names[:-1])}, & {names[-1]}"


def _parse_authors(author_fields: Sequence[str]) -> list:
    """BibTeX author strings — `Wilson, Hugh R. and Cowan, Jack D.` — as pybtex `Person`s.

    A BibTeX name is written either `First Last` or `Last, First`, and the ontology's citations carry both. Splitting on whitespace and calling the last word the surname therefore garbled every comma-ordered entry — `Wilson, Hugh R. and Cowan, Jack D.` rendered as `R., W. H., D., C. J.` — besides dropping particles and treating the `and others` truncation idiom as a person. Parsing is pybtex's job.
    """
    if Person is None:
        raise ImportError(PYBTEX_MISSING)
    return [Person(name) for field in author_fields for name in field.split(" and ")]


def render_citation(citation: Any, style: str = "apa") -> str:
    """Render an ontology citation instance as formatted text.

    Args:
        citation: An owlready2 instance with author, year, title, journal, volume, pages, label.
        style: 'bibtex' or 'apa'.

    Returns:
        str: The formatted citation.
    """
    persons = _parse_authors(citation.author)

    year = citation.year[0] if citation.year else "Unknown Year"
    title = citation.title[0] if citation.title else "Unknown Title"
    journal = citation.journal[0] if citation.journal else "Unknown Journal"
    volume = citation.volume[0] if citation.volume else "Unknown Volume"
    pages = citation.pages[0] if citation.pages else "Unknown Pages"
    label = citation.label[0] if citation.label else "UnknownLabel"

    if style.lower() == "bibtex":
        authors = " and ".join(_format_person(person) for person in persons)
        return (
            f"@article{{{label},\n    author = {{{authors}}},\n    title = {{{title}}},\n    "
            f"journal = {{{journal}}},\n    year = {{{year}}},\n    volume = {{{volume}}},\n    "
            f"pages = {{{pages}}}\n}}"
        )
    elif style.lower() == "apa":
        return f"{_format_authors(persons)} ({year}). {title}. *{journal}*, {volume}, {pages}."
    else:
        return "Unsupported citation style."


def get_citation(citation_key) -> str:
    """The bibliography entry *citation_key* as an APA 7 reference in Markdown: authors, year, title, the journal and volume in italics, issue, pages and the DOI as a link.

    Args:
        citation_key (str): The citation key to retrieve.

    Returns:
        str: The reference, or a message naming the key when the bibliography lacks it.
    """
    from pybtex.richtext import Text

    entry = load_bibliography().entries.get(citation_key)
    if entry is None:
        return f"Citation key '{citation_key}' not found."
    # plain text, without BibTeX's braces and accent commands
    fields = {name: str(Text.from_latex(value)) for name, value in entry.fields.items()}
    citation = f"{_format_authors(entry.persons.get('author', []))} ({fields.get('year', 'n.d.')}). {fields.get('title', '').rstrip('.')}."
    source = fields.get("journal") or fields.get("booktitle")
    if source:
        citation += f" *{source}*"
        if fields.get("volume"):
            citation += f", *{fields['volume']}*" + (f"({fields['number']})" if fields.get("number") else "")
        if fields.get("pages"):
            citation += f", {re.sub(r'-+', '–', fields['pages'])}"
        citation += "."
    elif fields.get("publisher"):
        citation += f" {fields['publisher']}."
    if fields.get("doi"):
        citation += f" <https://doi.org/{fields['doi']}>"
    return citation
