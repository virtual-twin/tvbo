"""Finds a file a record names, a network among them, and fetches one it names by its web address."""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from tvbo.common.addresses import without_credentials
from tvbo.common.files import written_whole
from tvbo.specify.sources.node_order import reconcile_mode
from tvbo.specify.sources.references import names_a_container, reference_text

logger = logging.getLogger(__name__)

NETWORK_SIDECARS = (".yaml", ".yml", ".json")
"""The file types a network's sidecar is written in. A result container is HDF5, so one of these under ``iri`` names a network."""


@functools.cache
def _downloaded(url: str):
    """The file at the web address *url*, in a temporary file kept for this process, so several members of one archive come from one download."""
    import requests

    download = tempfile.TemporaryFile()
    with requests.get(url, timeout=60, stream=True) as response:
        response.raise_for_status()
        for block in response.iter_content(1 << 20):
            download.write(block)
    return download


def fetch(url: str, target: Path, sha256: str, member: str | None = None) -> None:
    """Write the file at the web address *url*, or the file *member* of the zip archive there, to *target*, checked by its checksum *sha256*.

    Refused, naming the address: one that gives no file, no archive to read *member* from or an archive without it, and a file with another checksum. *target* is not written then.
    """
    import requests

    address = without_credentials(url)
    try:
        content = download = _downloaded(url)
    except requests.RequestException as error:
        answer = error.response  # the error's own text repeats the whole address
        reason = type(error).__name__ if answer is None else f"{answer.status_code} {answer.reason}"
        raise FileNotFoundError(f"{target} is not on this machine, and fetching it from {address} failed: {reason}.") from None
    download.seek(0)
    if member:
        if not zipfile.is_zipfile(download):
            raise FileNotFoundError(f"{address} gives no zip archive to read {member!r} from.")
        archive = zipfile.ZipFile(download)
        if member not in archive.namelist():
            raise FileNotFoundError(f"The archive at {address} holds no {member!r}; it holds {archive.namelist()}.")
        content = archive.open(member)
    target.parent.mkdir(parents=True, exist_ok=True)
    with written_whole(target) as part:
        with part.open("w+b") as written:
            shutil.copyfileobj(content, written)
            written.seek(0)
            found = hashlib.file_digest(written, "sha256").hexdigest()
        if found != sha256:
            raise ValueError(f"The file at {address} has SHA-256 {found}, and {target.name} is declared with {sha256}.")
    logger.info("fetched %s from %s", target, address)


def curated_network_sidecar(iri: str) -> str | None:
    """The YAML sidecar of the curated network *iri* addresses, or ``None`` when it addresses none.

    An unscoped name or a ``networks/`` one addresses a network, a scope of another folder none (:func:`tvbo.explore.database.curated_key`). Only the registry's ``FileNotFoundError`` means no curated network: an IRI that several networks answer to raises, and so does a missing database.
    """
    from tvbo.explore.database import curated_key, resolve

    local = curated_key(iri, "Network")
    if local is None:
        return None
    try:
        return str(resolve("Network", local))
    except FileNotFoundError:
        return None


def network_file(iri, source_dir=None) -> Path | None:
    """The sidecar of the network an ``iri`` names, or ``None`` when it names something else.

    A network is named by its sidecar on disk, as written or relative to the study that holds *source_dir*, or by the exact id of a curated one (``tvbo:<file stem>``). An ``exp/`` or ``ana/`` scope, a bare experiment number and any other existing file name a result container, which :func:`place_named` resolves.
    """
    if not iri or names_a_container(iri):
        return None
    for path in _places(iri, source_dir):
        if path.is_file():
            return path if path.suffix.lower() in NETWORK_SIDECARS else None
    from tvbo.explore.database import local_name

    curated = curated_network_sidecar(str(iri))
    return Path(curated) if curated and Path(curated).stem.lower() == local_name(str(iri)).lower() else None


def located(iri, source_dir, what: str) -> Path:
    """The first of :func:`_places` where *iri* exists, made absolute with its links kept; refused where it is at none of them, the message opening with *what*."""
    places = _places(iri, source_dir)
    found = next((path for path in places if path.exists()), None)
    if found is None:
        raise FileNotFoundError(f"{what} at none of {[str(p) for p in places]}.")
    return Path(os.path.abspath(found))


def _places(iri, source_dir=None) -> list[Path]:
    """Where a filesystem ``iri`` may be: as written, then, when relative, under the study that holds *source_dir*."""
    given = Path(str(iri))
    places = [given]
    if source_dir and not given.is_absolute():
        from tvbo.specify.sources.study_layout import study_root

        try:
            places.append(Path(study_root(source_dir)) / given)
        except (StopIteration, LookupError, OSError):
            places.append(Path(source_dir) / given)
    return places


def file_iri(ref) -> str | None:
    """The ``iri`` of a reference that names a file or folder to hand over as its path, one that declares no ``output`` and no other WHERE, else ``None``."""
    iri = getattr(ref, "iri", None)
    if not iri or getattr(ref, "output", None) is not None:
        return None
    return None if any(getattr(ref, where, None) is not None for where in ("experiment", "analysis", "cohort")) else str(iri)


def file_path(ref, source_dir=None) -> Path | None:
    """The file or folder a reference names as a path (:func:`file_iri`), the first place :func:`_places` finds it, made absolute with its links kept, since a virtual environment's interpreter is a link that works only by its own path; ``None`` for a reference that names none.

    Refused, naming the reference: a ``sel``, ``transform`` or ``reconcile: by_label``, which have no meaning on a path, and a path at none of those places.
    """
    iri = file_iri(ref)
    if iri is None:
        return None
    unapplied = [name for name in ("sel", "transform") if getattr(ref, name, None)]
    unapplied += ["reconcile"] if reconcile_mode(ref) == "by_label" else []
    if unapplied:
        raise ValueError(
            f"{reference_text(ref)} declares no `output`, so a command reads it as a path, and {', '.join(unapplied)} has no meaning on a path; name the array to read in `output:`."
        )
    return located(iri, source_dir, f"{reference_text(ref)} names a file or folder")


def names_a_network(ref, source_dir=None) -> Path | None:
    """The network a reference reads a layer of (:func:`network_file`), or ``None``: an ``experiment`` or an ``analysis`` beside the ``iri`` is the WHERE, as in :func:`place_named`."""
    if any(getattr(ref, where, None) is not None for where in ("experiment", "analysis", "cohort")):
        return None
    return network_file(getattr(ref, "iri", None), source_dir)


def reference_from(folder: Path, target: Path) -> str:
    """*target* as a record in *folder* names it: relative to *folder*, or absolute when the two share no directory below the filesystem root, as on another volume or drive."""
    try:
        shared = os.path.commonpath([target, folder])
    except ValueError:
        return str(target)
    return str(target) if shared == target.anchor else os.path.relpath(target, folder)


def placed(path) -> Path:
    """The file *path* as an absolute path, its directory resolved and its own name kept, so a container git-annex replaced by a link into its store is still the file of that name in the dataset."""
    path = Path(path)
    return path.parent.resolve() / path.name
