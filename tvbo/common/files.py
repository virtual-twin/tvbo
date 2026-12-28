"""Writing a file so that no reader meets a part of it."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


@contextmanager
def written_whole(target: Path):
    """Yield the path of a partial file beside *target*, which takes *target*'s place once the block has written it and is removed when the block fails.

    A reader of *target* so never meets a part of it. The partial name is random because the writers of one file, such as the shards of a cluster job on a shared store or runs in separate containers, can have the same process id.
    """
    part = target.with_name(f".{target.name}.{uuid4().hex}.part")
    try:
        yield part
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
