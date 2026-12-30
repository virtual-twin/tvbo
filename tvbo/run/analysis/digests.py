"""What an analysis was made from, as digests of the files, the code, the networks and the environment it read, so a result that is out of date is known to be."""

from __future__ import annotations

import functools
import os
from contextvars import ContextVar
from functools import partial
from pathlib import Path

from tvbo.common.memo import memo_scope, read_once
from tvbo.specify.elaboration.analyses import analysis_name, analysis_refs, arg_items, argument_refs
from tvbo.specify.records import as_list, keyed_items, slot_of
from tvbo.specify.sources.files import fetch, file_iri, file_path, names_a_network
from tvbo.specify.sources.files import located as files_located

_NETWORKS: ContextVar[dict | None] = ContextVar("tvbo_networks_read", default=None)


def networks_read_once():
    """The scope of one run or one kit, in which :func:`networks_read` loads each network once: ordering a study's analyses asks every one of them what it reads, several times over. An analysis that computes with a network still loads its own."""
    return memo_scope(_NETWORKS)


def networks_read(analysis, source_dir=None, targets=None) -> dict:
    """The networks this analysis reads a layer of through an ``iri`` (:func:`tvbo.specify.sources.files.names_a_network`), as ``{iri: (sidecar path, the network it declares)}`` in argument order, a quantity's reading among *targets* included (:func:`analysis_refs`).

    What such a network reads is what the analysis reads, so its dependencies, its cohorts and its staleness digest all go through here. *source_dir* is the study a relative ``iri`` is written against.
    """
    return networks_named(analysis_refs(analysis, targets), source_dir)


def networks_named(refs, source_dir=None) -> dict:
    """The networks *refs* name by ``iri``, each loaded once, as :func:`networks_read` gives them."""
    from tvbo.specify.sources.network_io import load_declared_network

    out: dict = {}
    for used in refs:
        iri = slot_of(used, "iri")
        if iri is None or str(iri) in out:
            continue
        path = names_a_network(used, source_dir)
        if path is not None:
            out[str(iri)] = (path, read_once(_NETWORKS, Path(path).resolve(), partial(load_declared_network, path)))
    return out


def network_digests(analysis, source_dir=None, targets=None) -> dict:
    """A digest per network this analysis reads (:func:`networks_read`), a quantity's reading among *targets* included, over what changes the array it delivers: its declaration with every include expanded, and the bytes of the companion it holds its own arrays in.

    The cohorts and analyses the network reads are digested where an analysis's own are, through :func:`used_cohorts` and the dependency walk. A network whose ``data_file`` is changed while a run reads it (:func:`networks_read_once`) makes that run's results out of date.
    """
    import hashlib
    import json

    from tvbo.specify.sources import yaml_loader

    out: dict = {}
    for iri, (path, net) in networks_read(analysis, source_dir, targets).items():
        digest = hashlib.sha256(json.dumps(yaml_loader.load_as_dict(str(path)), sort_keys=True, default=str).encode())
        companion = getattr(getattr(net, "_store", None), "_path", None)
        if companion is not None and Path(companion).is_file():
            _update_with_file(digest, companion)
        out[iri] = digest.hexdigest()[:16]
    return out


def _update_with_file(digest, path):
    """*digest* updated with the bytes of the file at *path*, read in blocks, and returned."""
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest


def _declared_path(table, source_dir=None) -> Path:
    """Where the file a ``TableImport`` converts belongs: its ``source`` as written when absolute, else under *source_dir*, the directory of the recipe that declares it."""
    source = Path(str(slot_of(table, "source")))
    return source if source.is_absolute() or source_dir is None else Path(source_dir) / source


def _declared_sha256(table) -> str | None:
    """The ``SHA-256`` the ``digest`` of a ``TableImport`` declares, in lower case, or ``None``."""
    declared = dict(keyed_items(slot_of(table, "digest"), "digest")).get("SHA-256")
    return None if declared is None else str(getattr(declared, "value", declared)).lower()


def table_path(table, source_dir=None) -> Path:
    """The file a ``TableImport`` converts (:func:`_declared_path`), fetched from its ``url`` first where it is not there (:func:`tvbo.specify.sources.files.fetch`). A link to a file this machine does not hold is left as it is: git-annex keeps the file such a link stands for.

    Refused, naming the source: a ``member`` without a ``url``, a ``url`` without a ``SHA-256`` to check the fetched file by, and a file to fetch to a place outside *source_dir*, where a recipe from elsewhere would write over the machine it runs on.
    """
    path, url, member = _declared_path(table, source_dir), slot_of(table, "url"), slot_of(table, "member")
    if member and not url:
        raise ValueError(
            f"table {slot_of(table, 'source')!r}: `member` names a file in the archive at `url`, and it declares no `url`."
        )
    if url and not os.path.lexists(path):
        if not path.resolve().is_relative_to(Path(source_dir or ".").resolve()):
            raise ValueError(
                f"table {slot_of(table, 'source')!r}: a file is fetched only to a `source` inside the study, {Path(source_dir or '.').resolve()}."
            )
        sha256 = _declared_sha256(table)
        if sha256 is None:
            raise ValueError(
                f"table {slot_of(table, 'source')!r}: a file fetched from its `url` needs a `digest` by `SHA-256`."
            )
        fetch(str(url), path, sha256, member)
    return path


def table_digest(table, source_dir=None, algorithm: str = "SHA-256") -> str:
    """The hex checksum of the file a ``TableImport`` converts (:func:`table_path`), by *algorithm* as a ``Digest`` key spells it (``SHA-256``)."""
    import hashlib

    try:
        digest = hashlib.new(str(algorithm).replace("-", "").lower())
    except ValueError:
        raise ValueError(
            f"table {slot_of(table, 'source')!r}: no checksum function {algorithm!r}; declare its digest as `SHA-256`."
        ) from None
    return _update_with_file(digest, table_path(table, source_dir)).hexdigest()


@functools.cache
def _file_sha256(path: str, size: int, mtime_ns: int) -> bytes:
    """The SHA-256 of the bytes of the file at *path*, read once per process for each size and modification time it has, so a container image every check names is read once; a file rewritten in place keeping both, which no build, copy or editor does, would go unseen within that process."""
    import hashlib

    return _update_with_file(hashlib.sha256(), path).digest()


def _update_with_files(digest, root: Path, files):
    """*digest* updated with the path relative to *root*, the size and the content digest (:func:`_file_sha256`) of each of *files* in sorted order, a link by its target's, and returned."""
    for file in sorted(set(files)):
        stat = os.stat(file)
        digest.update(f"{os.path.relpath(file, root)}\0{stat.st_size}\0".encode())
        digest.update(_file_sha256(os.path.abspath(file), stat.st_size, stat.st_mtime_ns))
    return digest


def tree_files(folder: Path) -> list[Path]:
    """Every file beneath *folder*, never entering a hidden folder (``.git``, ``.venv``) or an interpreter's cache (``__pycache__``), and without the ``.DS_Store`` macOS leaves in a folder it shows."""
    files = []
    for top, folders, names in os.walk(folder):
        folders[:] = [name for name in folders if not name.startswith(".") and name != "__pycache__"]
        files += [path for path in (Path(top, name) for name in names if name != ".DS_Store") if path.is_file()]
    return files


def _code_files(folder: Path, names=None) -> list[Path]:
    """The files of the importable code at the top of *folder*: every file of each package folder holding an ``__init__.py`` (:func:`tree_files`) and each module file (``.py``, or a compiled ``.so`` or ``.pyd``), of the packages and modules in *names* where given. Data, tooling, nested environments and namespace packages beside them are never read."""
    files = []
    for entry in Path(folder).iterdir():
        if entry.name.startswith(".") or (names is not None and entry.name.partition(".")[0] not in names):
            continue
        if entry.is_dir() and (entry / "__init__.py").is_file():
            files += tree_files(entry)
        elif entry.is_file() and entry.suffix in (".py", ".so", ".pyd"):
            files.append(entry)
    return files


def _update_with_path(digest, path):
    """*digest* updated with what the file or folder at *path* holds (:func:`_update_with_files`), and returned: a file by its own content, a folder by every file beneath it (:func:`tree_files`), a link by its target's."""
    path = Path(path)
    return (
        _update_with_files(digest, path, tree_files(path))
        if path.is_dir()
        else _update_with_files(digest, path.parent, [path])
    )


def environment_prefix(path) -> Path | None:
    """The prefix of the venv or conda environment whose interpreter *path* is, a file under the ``bin/`` of a folder that holds ``pyvenv.cfg`` or ``conda-meta/``, else ``None``."""
    path = Path(path)
    prefix = path.parent.parent
    marked = (prefix / "pyvenv.cfg").is_file() or (prefix / "conda-meta").is_dir()
    return prefix if path.parent.name == "bin" and marked else None


def _added_folders(packages: Path) -> list[tuple[Path, frozenset | None]]:
    """The folders beside the ``site-packages`` folder *packages* that its environment imports installed code from, each with the names of the packages and modules it provides there, ``None`` for any: each folder a path file (``*.pth``) adds, a path file's ``import`` lines being code and not folders, and the project of each distribution installed in editable mode (``direct_url.json`` with ``dir_info.editable``) with its ``src/``, of the names its ``top_level.txt`` lists where it has one."""
    import json
    from urllib.parse import unquote, urlparse

    added = []
    for line in (line.strip() for path in packages.glob("*.pth") for line in path.read_text(errors="replace").splitlines()):
        if line and not line.startswith(("#", "import ", "import\t")) and (packages / line).is_dir():
            added.append((packages / line, None))
    for url in packages.glob("*.dist-info/direct_url.json"):
        info = json.loads(url.read_text())
        if (info.get("dir_info") or {}).get("editable") and str(info.get("url", "")).startswith("file://"):
            listed = url.with_name("top_level.txt")
            names = frozenset(listed.read_text().split()) if listed.is_file() else None
            project = Path(unquote(urlparse(info["url"]).path))
            added += [(project, names), (project / "src", names)]
    return [(folder, names) for folder, names in added if folder.is_dir()]


def environment_folders(prefix) -> list[Path]:
    """The folders the venv or conda environment at *prefix* imports installed code from, beside the interpreter's own library: each ``site-packages`` and each folder it adds (:func:`_added_folders`)."""
    folders = []
    for packages in Path(prefix).glob("lib/python*/site-packages"):
        folders += [packages, *(folder for folder, _ in _added_folders(packages))]
    return list(dict.fromkeys(folders))


def _update_with_prefix(digest, prefix):
    """*digest* updated with what the venv or conda environment at *prefix* runs (:func:`_update_with_files`), and returned: its interpreter, the record each installed distribution keeps of its files (``*.dist-info/RECORD``, ``conda-meta/*.json``), its path files (``*.pth``), and the importable code of each folder it adds beside ``site-packages`` (:func:`_added_folders`, :func:`_code_files`). A file in ``site-packages`` edited by hand, its record unchanged, is therefore no change."""
    prefix = Path(prefix)
    files = [prefix / "bin" / "python", *prefix.glob("conda-meta/*.json")]
    for packages in prefix.glob("lib/python*/site-packages"):
        files += [*packages.glob("*.dist-info/RECORD"), *packages.glob("*.pth")]
        files += [file for folder, names in _added_folders(packages) for file in _code_files(folder, names)]
    return _update_with_files(digest, prefix, [file for file in files if file.exists()])


INTERPRETER_SLOTS = ("environment_type", "dataLocation", "container_image")
"""The slots of a ``SoftwareEnvironment`` that name an interpreter (:func:`interpreter_environment`)."""


def interpreter_environment(analysis):
    """The analysis's ``environment`` where it names an interpreter its library calls run in, any of :data:`INTERPRETER_SLOTS` set, else ``None``: an environment that only lists the packages its code needs (``requirements``) is provisioned by the workflow kit and leaves the analysis on its own renderer."""
    environment = slot_of(analysis, "environment")
    return environment if any(slot_of(environment, slot) for slot in INTERPRETER_SLOTS) else None


def environment_location(analysis, source_dir=None) -> dict | None:
    """The interpreter ``environment`` the analysis declares (:func:`interpreter_environment`), located: its ``environment_type`` and either the absolute prefix (``dataLocation``) of a venv or conda environment or the image (``container_image``) of a docker or singularity one, a path found where a file reference's is (:func:`tvbo.specify.sources.files.located`), a ``scheme://`` reference kept as written and a docker image named without one read as ``docker://``; ``None`` for an analysis that declares none, or one that only lists packages.

    Refused, naming the analysis: an environment of another or no type, a docker or singularity one with no image, and a prefix that holds no interpreter or an image file that is not there.
    """
    environment = interpreter_environment(analysis)
    if environment is None:
        return None
    from tvbo.run.runtimes.environment import INTERPRETERS

    where = f"analysis {analysis_name(analysis)!r}"
    kind = str(getattr(slot_of(environment, "environment_type"), "value", slot_of(environment, "environment_type")) or "")

    def found(text):
        return str(files_located(str(text), source_dir, f"{where}: its environment names {text},"))

    if kind in INTERPRETERS:
        prefix = found(slot_of(environment, "dataLocation") or "")
        if not (Path(prefix) / INTERPRETERS[kind]).exists():
            raise FileNotFoundError(f"{where}: the {kind} environment {prefix} holds no interpreter {INTERPRETERS[kind]}.")
        return {"environment_type": kind, "dataLocation": prefix}
    if kind in ("docker", "singularity"):
        image = str(slot_of(environment, "container_image") or "")
        if not image:
            raise ValueError(f"{where}: declares a {kind} `environment` with no `container_image`.")
        if "://" not in image:
            image = f"docker://{image}" if kind == "docker" else found(image)
        return {"environment_type": kind, "container_image": image}
    raise ValueError(
        f"{where}: declares an `environment` whose `environment_type` is {kind or 'unset'}; an analysis runs in a venv, conda, docker or singularity environment."
    )


def _environment_digest(located: dict) -> str | None:
    """The digest of what a located environment (:func:`environment_location`) runs: a prefix by :func:`_update_with_prefix`, an image file by its bytes, an image reference pinned to its content (``@sha256:``) by its text, and ``None`` for a reference by tag, whose content can change under the same name."""
    import hashlib

    if "dataLocation" in located:
        return _update_with_prefix(hashlib.sha256(), located["dataLocation"]).hexdigest()[:16]
    image = located["container_image"]
    if "://" not in image:
        return _update_with_path(hashlib.sha256(), image).hexdigest()[:16]
    return hashlib.sha256(image.encode()).hexdigest()[:16] if "@sha256:" in image else None


def taken_as_path(analysis, arg) -> bool:
    """Whether the ``callable.command`` of *analysis* takes the argument *arg* as a path: one whose ``used:`` names a file or folder (:func:`tvbo.specify.sources.files.file_iri`)."""
    return slot_of(slot_of(analysis, "callable"), "command") is not None and file_iri(slot_of(arg, "used")) is not None


def command_path(arg, where: str, source_dir=None) -> Path:
    """The path a command takes for the argument *arg* (:func:`tvbo.specify.sources.files.file_path`), the one place such a reference reads as a path, refused naming *where*."""
    try:
        return file_path(slot_of(arg, "used"), source_dir)
    except (FileNotFoundError, ValueError) as e:
        raise type(e)(f"{where}: {e}") from e


def command_paths(analysis, source_dir=None) -> dict:
    """The arguments a ``callable.command`` takes as paths, by name, each as that path (:func:`taken_as_path`, :func:`command_path`); none for an analysis that runs no command."""
    name = analysis_name(analysis)
    return {
        key: command_path(arg, f"analysis {name!r}, argument {key!r}", source_dir)
        for key, arg in arg_items(slot_of(analysis, "arguments"))
        if taken_as_path(analysis, arg)
    }


def foreign_files(analysis) -> list[str]:
    """The files of a foreign format (:func:`tvbo.generate.formats.is_foreign`) the arguments of *analysis* name, as written, whether or not this machine holds them: each string of an argument's ``value``, an item of a list included, which its call is handed to read itself, and the ``iri`` of each reference an argument reads (:func:`argument_refs`), a ``stack``'s entries included. Such a file is read in one place, an analysis's ``table`` (:func:`convert_table`), so an analysis naming one in its arguments needs a reader of its own wherever it runs."""
    from tvbo.generate.formats import is_foreign

    named = [
        v
        for _, arg in arg_items(slot_of(analysis, "arguments"))
        for v in [*as_list(slot_of(arg, "value")), *(slot_of(ref, "iri") for ref in argument_refs(arg))]
    ]
    return [v for v in named if isinstance(v, str) and is_foreign(v)]


def source_digests(analysis, source_dir=None, sha256: str | None = None, targets=None) -> dict:
    """What the analysis reads from outside the study's containers, each by a digest that changes when it does: the networks it reads a layer of (:func:`network_digests`), each target quantity it reads among *targets*, the study's, by the declaration of its published side under ``quantity <name>`` (:func:`tvbo.specify.sources.quantities.published_quantity`), the file its ``table`` converts, by its bytes, *sha256* when the caller has hashed it already and the checksum it declares when it is still to be fetched, and each file or folder its command takes as a path (:func:`command_paths`), by what it holds (:func:`_update_with_path`), or for the interpreter of a venv or conda environment by what that environment runs (:func:`_update_with_prefix`), under the ``iri`` that names it, and under ``environment`` the environment it runs in (:func:`_environment_digest`), ``None`` for an image named by a tag alone. An analysis that reads none of them has none."""
    import hashlib

    from tvbo.run.study.manifest import analysis_fingerprint
    from tvbo.specify.sources.quantities import published_quantity

    table = slot_of(analysis, "table")
    out = network_digests(analysis, source_dir, targets)
    for ref in analysis_refs(analysis):
        if slot_of(ref, "quantity") is not None:
            out[f"quantity {ref.quantity}"] = analysis_fingerprint(published_quantity(ref, targets).published)
    if table is not None:
        if sha256 is None and slot_of(table, "url") and not _declared_path(table, source_dir).exists():
            sha256 = _declared_sha256(table)
        out[str(slot_of(table, "source"))] = (sha256 or table_digest(table, source_dir))[:16]
    arguments = dict(arg_items(slot_of(analysis, "arguments")))
    for key, path in command_paths(analysis, source_dir).items():
        prefix = environment_prefix(path)
        digest = _update_with_prefix(hashlib.sha256(), prefix) if prefix else _update_with_path(hashlib.sha256(), path)
        out[str(slot_of(slot_of(arguments[key], "used"), "iri"))] = digest.hexdigest()[:16]
    located = environment_location(analysis, source_dir)
    if located is not None:
        out["environment"] = _environment_digest(located)
    return out
