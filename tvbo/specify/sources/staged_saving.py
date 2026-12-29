"""Writes a set of files beside each other and moves them into place together."""

import os
import shutil
import socket
import tempfile
from contextlib import contextmanager
from pathlib import Path


def _staging_prefix(last: str) -> str:
    """The start of the name of each directory a save of the file *last* on this host writes into (:func:`saving_into`), which says what a killed save left behind and on which host it ran."""
    return f".{last}.unfinished-tvbo-save-{socket.gethostname()}@"


def _remove_stale_staging(folder: Path, last: str) -> None:
    """Remove each directory a save of *last* into *folder* on this host left behind when it was killed, and no other: one named by :func:`_staging_prefix` for *last* whose process has ended. A process id says nothing on another host, so the directory of a save on another host sharing the filesystem is kept."""
    prefix = _staging_prefix(last)
    for leftover in folder.iterdir():
        pid = leftover.name[len(prefix) :].partition("-")[0]
        if leftover.name.startswith(prefix) and leftover.is_dir() and pid.isdigit() and not _process_runs(int(pid)):
            shutil.rmtree(leftover)


def _process_runs(pid: int) -> bool:
    """Whether a process with the id *pid* runs, one this user may not signal included."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


@contextmanager
def saving_into(folder: Path, last: str):
    """A fresh directory in *folder* for a save to write its files into, each moved onto its own name in *folder* once the block succeeds, *last* (the sidecar) after the others, replacing what was there. A block that raises leaves *folder* as it was, so a save that fails truncates no companion and leaves no sidecar naming files it did not write.

    The directory is named ``.<last>.unfinished-tvbo-save-<host>@<process id>-<random>`` (:func:`_staging_prefix`), so a save that is killed outright, which runs no cleanup, leaves a directory that says what it is, and the next save of *last* into *folder* on the same host removes it (:func:`_remove_stale_staging`).
    """
    _remove_stale_staging(folder, last)
    staging = Path(tempfile.mkdtemp(prefix=f"{_staging_prefix(last)}{os.getpid()}-", dir=folder))
    try:
        yield staging
        for written in sorted(staging.iterdir(), key=lambda p: p.name == last):
            target = folder / written.name
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            os.replace(written, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
