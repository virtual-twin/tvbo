# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""The bundled literature bibliography, keyed by citekey.

`tvbo/explore/database/references.bib` is the single source of bibliographic metadata, shared with the ontology generators (`scripts/ontology/_bib.py`).
"""

from functools import lru_cache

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
