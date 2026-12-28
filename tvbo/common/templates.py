# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""The one way every Mako template in tvbo is found and rendered.

A template lies beside the code that renders it, in the folder of its tool, report or workflow engine, and is asked for by its file name alone, which is unique in the package.
"""

import hashlib
import os
import tempfile
from os.path import join
from pathlib import Path

from mako.lookup import TemplateLookup

_PACKAGE = Path(__file__).resolve().parents[1]


def _mako_module_dir() -> str:
    """A writable directory for mako's compiled-template cache.

    Mako compiles each template to a ``.py`` module and caches it here. The obvious home — a ``modules/`` dir beside the templates — is read-only whenever tvbo is installed read-only, most sharply inside a container: the first render at runtime then dies with ``OSError: [Errno 30] Read-only file system`` (and only at runtime, since the package dir is writable during local dev). Default to a per-user dir under the system temp instead, which is writable and, under SLURM, node-local so concurrent jobs on different nodes don't share it. ``TVBO_MAKO_CACHE`` overrides.

    The directory is keyed on the package folder as well as the user. Mako names a compiled module after the template's URI, which is relative to the lookup directories, so two checkouts of tvbo — a second worktree, an editable install beside a container's site-packages — map their own copy of ``_lems_componenttype.xml.mako`` onto the same cached module. Whichever rendered last wins, and mako's mtime freshness check compares against that foreign source, so the loser silently renders the other checkout's template and fails as ``'Undefined' object is not callable`` naming a helper the template it thinks it rendered does not define.
    """
    override = os.environ.get("TVBO_MAKO_CACHE")
    if override:
        return override
    # Scope by numeric uid, not by name: mako writes generated .py modules here and imports them back, and the system temp dir is world-writable. `getpass.getuser()` reads $LOGNAME/$USER first, so on a shared host another account could point tvbo at a directory it controls.
    if hasattr(os, "getuid"):
        who = str(os.getuid())
    else:
        import getpass  # no uid to scope by (Windows); fall back to the account name

        who = getpass.getuser()
    where = hashlib.sha256(str(_PACKAGE).encode()).hexdigest()[:12]
    return join(tempfile.gettempdir(), f"tvbo-mako-{who}-{where}")


lookup = TemplateLookup(
    directories=sorted(
        {str(path.parent) for stage in ("generate", "run", "report") for path in (_PACKAGE / stage).rglob("*.mako")}
    ),
    module_directory=join(_mako_module_dir(), "strict"),
    strict_undefined=True,
)
"""Finds a template by its file name; ``lookup.get_template("tvbo-tvb-model.py.mako")``. A name a template reads and nobody gives raises. Mako writes that rule into the compiled module and does not compile again when the setting alone changed, so the modules lie in a folder of their own."""


def render(name: str, /, **context) -> str:
    """The template *name* filled from *context*."""
    return lookup.get_template(name).render(**context)


def render_def(name: str, part: str, /, **context) -> str:
    """The def *part* of the template *name* alone, filled from *context*."""
    return lookup.get_template(name).get_def(part).render(**context)
