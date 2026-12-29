"""Web addresses as they may be shown."""

from __future__ import annotations

import re

_WEB_ADDRESS = re.compile(r"(https?://)(?:[^/\s@]*@)?([^\s?#]*)\S*")
"""A web address in a text: its scheme, then its host and path, without the user, query and fragment around them."""


def without_credentials(text: str) -> str:
    """*text* with every web address in it cut to its host and path, since the user or the query of one can hold a password or an access token."""
    return _WEB_ADDRESS.sub(r"\1\2", text)
