"""Run a study's declarative ``analyses:`` and persist each as its own container.

A study reports quantities that no simulation produced — a basis decomposition of empirical maps, a spectrum, a permutation test — and reductions that span several experiments. ``SimulationStudy.analyses`` declares each as the same ``FunctionCall`` a ``Parameter.producer`` uses, and this module is what executes one: resolve its arguments (a literal ``value``, or a ``used:`` DataRef reading an experiment, another analysis, or a dataset), call it, and write the result to ``<results_root>/ana-<name>_result.h5`` beside its one YAML provenance sidecar.

That path is the container convention every consumer already resolves, so a figure layer binds an analysis exactly as it binds a run. Arrays are written through xarray untouched: an invocation that returns labelled ``DataArray``s keeps its dims and coordinates, which is what lets a grammar panel name them in an ``encoding``.

Which backend renders an analysis is declared, not assumed — ``Analysis.execution`` carries the same choice a ``SimulationExperiment`` makes. :data:`RENDERERS` maps a backend name to the renderer that runs it; a backend with no renderer raises rather than being quietly run by another.

The ``used:`` edges also order the work. :func:`schedule` splits the analyses into those that run before the experiments (an experiment may source one through a parameter) and those that run after (they read an experiment's result), each topologically ordered.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import itertools
import logging
import numbers
import os
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from tvbo.data import dataref as _dref
from tvbo.utils import as_list, is_int, keyed_items

logger = logging.getLogger("tvbo.run")

__all__ = [
    "RENDERERS",
    "analysis_closure",
    "analysis_name",
    "analysis_refs",
    "argument_refs",
    "argument_value",
    "container_path",
    "dependencies",
    "dependents_of",
    "environment_location",
    "interpreter_environment",
    "prepare_calls",
    "render_command",
    "render_environment",
    "render_inprocess",
    "render_tvboptim",
    "run_analyses",
    "run_analysis",
    "schedule",
    "study_analyses",
    "used_cohorts",
]


def _slot(obj: Any, name: str, default: Any = None) -> Any:
    """Attribute or mapping item ``name``, tolerating both object and dict spellings."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    value = getattr(obj, name, default)
    return default if value is None else value


def analysis_name(analysis) -> str:
    """The analysis's declared name — its container key and its identity in a ``used:``."""
    name = _slot(analysis, "name")
    if not name:
        raise ValueError(
            "A study `analyses:` entry needs a `name:` — it keys the analysis's result "
            "container and is how a figure or another analysis references it."
        )
    return str(name)


def _arg_items(arguments, kind: str = "arguments") -> list[tuple[str, Any]]:
    """``(name, Argument)`` pairs of an argument collection in either spelling (:func:`tvbo.utils.keyed_items`), each name a plain ``str`` so it can key a call and a YAML record alike."""
    return [(str(key), arg) for key, arg in keyed_items(arguments, kind)]


def argument_refs(arg) -> list:
    """Every DataRef one argument reads: its ``used``, or the ``used`` of each entry of its ``stack``."""
    used = _slot(arg, "used")
    return ([used] if used is not None else []) + [
        _slot(item, "used") for item in as_list(_slot(_slot(arg, "stack"), "entries"))
    ]


def analysis_refs(analysis, targets=None) -> list:
    """Every DataRef the analysis reads, its arguments' (:func:`argument_refs`) in argument order, each reading a target quantity among *targets*, the study's ``targets:``, followed by the reference that quantity's published side reads (:func:`tvbo.analysis.targets.quantity_readings`), then those labelling its table's axes (``TableIndex.labels``), each followed by those a ``sel`` of it reads its labels from (:func:`tvbo.data.dataref.with_label_references`): what its dependencies, its cohorts, the networks it reads and its provenance are taken from."""
    from tvbo.analysis.targets import quantity_readings

    labels = [ref for _, _, by in _table_indexes(_slot(analysis, "table")) if (ref := _slot(by, "labels")) is not None]
    refs = [ref for _, arg in _arg_items(_slot(analysis, "arguments")) for ref in argument_refs(arg)]
    return _dref.with_label_references(quantity_readings(refs, targets) + labels)


# --------------------------------------------------------------------------- WHERE


def container_path(name: str, results_root=None) -> Path:
    """Path an analysis named ``name`` writes, whether or not it exists yet.

    The layout itself is defined once, by :func:`tvbo.data.dataref.locate_analysis_container`; this is its write-side counterpart, which must not raise on a container that has not been produced.
    """
    return _dref.analysis_container_path(results_root, name)


# ---------------------------------------------------------------------------- order


def networks_read(analysis, source_dir=None, targets=None) -> dict:
    """The networks this analysis reads a layer of through an ``iri`` (:func:`tvbo.data.dataref.names_a_network`), as ``{iri: (sidecar path, the network it declares)}`` in argument order, a quantity's reading among *targets* included (:func:`analysis_refs`).

    What such a network reads is what the analysis reads, so its dependencies, its cohorts and its staleness digest all go through here. *source_dir* is the study a relative ``iri`` is written against.
    """
    from tvbo.data.network_io import load_declared_network

    out: dict = {}
    for used in analysis_refs(analysis, targets):
        iri = _slot(used, "iri")
        if iri is None or str(iri) in out:
            continue
        path = _dref.names_a_network(used, source_dir)
        if path is not None:
            out[str(iri)] = (path, load_declared_network(path))
    return out


def network_digests(analysis, source_dir=None, targets=None) -> dict:
    """A digest per network this analysis reads (:func:`networks_read`), a quantity's reading among *targets* included, over what changes the array it delivers: its declaration with every include expanded, and the bytes of the companion it holds its own arrays in.

    The cohorts and analyses the network reads are digested where an analysis's own are, through :func:`used_cohorts` and the dependency walk.
    """
    import hashlib
    import json

    from tvbo.utils import yaml_loader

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


def table_path(table, source_dir=None) -> Path:
    """The file a ``TableImport`` converts: its ``source`` as written when absolute, else under *source_dir*, the directory of the recipe that declares it."""
    source = Path(str(_slot(table, "source")))
    return source if source.is_absolute() or source_dir is None else Path(source_dir) / source


def table_digest(table, source_dir=None, algorithm: str = "SHA-256") -> str:
    """The hex checksum of the file a ``TableImport`` converts (:func:`table_path`), by *algorithm* as a ``Digest`` key spells it (``SHA-256``)."""
    import hashlib

    try:
        digest = hashlib.new(str(algorithm).replace("-", "").lower())
    except ValueError:
        raise ValueError(
            f"table {_slot(table, 'source')!r}: no checksum function {algorithm!r}; declare its digest as `SHA-256`."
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


def _tree_files(folder: Path) -> list[Path]:
    """Every file beneath *folder*, never entering a hidden folder (``.git``, ``.venv``) or an interpreter's cache (``__pycache__``), and without the ``.DS_Store`` macOS leaves in a folder it shows."""
    files = []
    for top, folders, names in os.walk(folder):
        folders[:] = [name for name in folders if not name.startswith(".") and name != "__pycache__"]
        files += [path for path in (Path(top, name) for name in names if name != ".DS_Store") if path.is_file()]
    return files


def _code_files(folder: Path, names=None) -> list[Path]:
    """The files of the importable code at the top of *folder*: every file of each package folder holding an ``__init__.py`` (:func:`_tree_files`) and each module file (``.py``, or a compiled ``.so`` or ``.pyd``), of the packages and modules in *names* where given. Data, tooling, nested environments and namespace packages beside them are never read."""
    files = []
    for entry in Path(folder).iterdir():
        if entry.name.startswith(".") or (names is not None and entry.name.partition(".")[0] not in names):
            continue
        if entry.is_dir() and (entry / "__init__.py").is_file():
            files += _tree_files(entry)
        elif entry.is_file() and entry.suffix in (".py", ".so", ".pyd"):
            files.append(entry)
    return files


def _update_with_path(digest, path):
    """*digest* updated with what the file or folder at *path* holds (:func:`_update_with_files`), and returned: a file by its own content, a folder by every file beneath it (:func:`_tree_files`), a link by its target's."""
    path = Path(path)
    return (
        _update_with_files(digest, path, _tree_files(path))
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
    environment = _slot(analysis, "environment")
    return environment if any(_slot(environment, slot) for slot in INTERPRETER_SLOTS) else None


def environment_location(analysis, source_dir=None) -> dict | None:
    """The interpreter ``environment`` the analysis declares (:func:`interpreter_environment`), located: its ``environment_type`` and either the absolute prefix (``dataLocation``) of a venv or conda environment or the image (``container_image``) of a docker or singularity one, a path found where a file reference's is (:func:`tvbo.data.dataref.located`), a ``scheme://`` reference kept as written and a docker image named without one read as ``docker://``; ``None`` for an analysis that declares none, or one that only lists packages.

    Refused, naming the analysis: an environment of another or no type, a docker or singularity one with no image, and a prefix that holds no interpreter or an image file that is not there.
    """
    environment = interpreter_environment(analysis)
    if environment is None:
        return None
    from tvbo.run.environment import INTERPRETERS

    where = f"analysis {analysis_name(analysis)!r}"
    kind = str(getattr(_slot(environment, "environment_type"), "value", _slot(environment, "environment_type")) or "")

    def found(text):
        return str(_dref.located(str(text), source_dir, f"{where}: its environment names {text},"))

    if kind in INTERPRETERS:
        prefix = found(_slot(environment, "dataLocation") or "")
        if not (Path(prefix) / INTERPRETERS[kind]).exists():
            raise FileNotFoundError(f"{where}: the {kind} environment {prefix} holds no interpreter {INTERPRETERS[kind]}.")
        return {"environment_type": kind, "dataLocation": prefix}
    if kind in ("docker", "singularity"):
        image = str(_slot(environment, "container_image") or "")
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


def _taken_as_path(analysis, arg) -> bool:
    """Whether the ``callable.command`` of *analysis* takes the argument *arg* as a path: one whose ``used:`` names a file or folder (:func:`tvbo.data.dataref.file_iri`)."""
    return _slot(_slot(analysis, "callable"), "command") is not None and _dref.file_iri(_slot(arg, "used")) is not None


def _command_path(arg, where: str, source_dir=None) -> Path:
    """The path a command takes for the argument *arg* (:func:`tvbo.data.dataref.file_path`), the one place such a reference reads as a path, refused naming *where*."""
    try:
        return _dref.file_path(_slot(arg, "used"), source_dir)
    except (FileNotFoundError, ValueError) as e:
        raise type(e)(f"{where}: {e}") from e


def command_paths(analysis, source_dir=None) -> dict:
    """The arguments a ``callable.command`` takes as paths, by name, each as that path (:func:`_taken_as_path`, :func:`_command_path`); none for an analysis that runs no command."""
    name = analysis_name(analysis)
    return {
        key: _command_path(arg, f"analysis {name!r}, argument {key!r}", source_dir)
        for key, arg in _arg_items(_slot(analysis, "arguments"))
        if _taken_as_path(analysis, arg)
    }


def foreign_files(analysis) -> list[str]:
    """The files of a foreign format (:func:`tvbo.export.is_foreign`) the arguments of *analysis* name, as written, whether or not this machine holds them: each string of an argument's ``value``, an item of a list included, which its call is handed to read itself, and the ``iri`` of each reference an argument reads (:func:`argument_refs`), a ``stack``'s entries included. Such a file is read in one place, an analysis's ``table`` (:func:`convert_table`), so an analysis naming one in its arguments needs a reader of its own wherever it runs."""
    from tvbo.export import is_foreign

    named = [
        v
        for _, arg in _arg_items(_slot(analysis, "arguments"))
        for v in [*as_list(_slot(arg, "value")), *(_slot(ref, "iri") for ref in argument_refs(arg))]
    ]
    return [v for v in named if isinstance(v, str) and is_foreign(v)]


def source_digests(analysis, source_dir=None, sha256: str | None = None, targets=None) -> dict:
    """What the analysis reads from outside the study's containers, each by a digest that changes when it does: the networks it reads a layer of (:func:`network_digests`), each target quantity it reads among *targets*, the study's, by the declaration of its published side under ``quantity <name>`` (:func:`tvbo.analysis.targets.published_quantity`), the file its ``table`` converts, by its bytes, *sha256* when the caller has hashed it already, and each file or folder its command takes as a path (:func:`command_paths`), by what it holds (:func:`_update_with_path`), or for the interpreter of a venv or conda environment by what that environment runs (:func:`_update_with_prefix`), under the ``iri`` that names it, and under ``environment`` the environment it runs in (:func:`_environment_digest`), ``None`` for an image named by a tag alone. An analysis that reads none of them has none."""
    import hashlib

    from tvbo.analysis.targets import published_quantity
    from tvbo.data.study_manifest import _analysis_fingerprint

    table = _slot(analysis, "table")
    out = network_digests(analysis, source_dir, targets)
    for ref in analysis_refs(analysis):
        if _slot(ref, "quantity") is not None:
            out[f"quantity {ref.quantity}"] = _analysis_fingerprint(published_quantity(ref, targets).published)
    if table is not None:
        out[str(_slot(table, "source"))] = (sha256 or table_digest(table, source_dir))[:16]
    arguments = dict(_arg_items(_slot(analysis, "arguments")))
    for key, path in command_paths(analysis, source_dir).items():
        prefix = environment_prefix(path)
        digest = _update_with_prefix(hashlib.sha256(), prefix) if prefix else _update_with_path(hashlib.sha256(), path)
        out[str(_slot(_slot(arguments[key], "used"), "iri"))] = digest.hexdigest()[:16]
    located = environment_location(analysis, source_dir)
    if located is not None:
        out["environment"] = _environment_digest(located)
    return out


TABLE_VARIABLE_SLOTS = ("name", "sheet", "range", "column", "dims", "dtype", "unit", "description", "locus")
"""The slots of a ``TableVariable`` the importer reads beside its ``index``."""

TABLE_INDEX_SLOTS = ("column", "sheet", "range", "positional", "unit")
"""The slots of a ``TableIndex`` the importer reads."""


def _table_indexes(table):
    """``(variable, dim, entry)`` for each ``index`` entry of each variable of *table*, in declaration order."""
    for _, var in keyed_items(_slot(table, "variables"), "variables"):
        for dim, by in _arg_items(_slot(var, "index"), "index"):
            yield var, str(dim), by


def convert_table(analysis, source_dir=None, sha256: str | None = None, refs: dict | None = None):
    """The arrays an analysis's ``table`` declares, read from its file by the importer its ``format`` names, or its suffix names (:mod:`tvbo.export.registry`); *sha256* is the file's checksum when the caller has taken it already. A dim whose ``index`` gives ``labels`` takes the labels the reference carries (:func:`_index_labels`), read against *refs*, the context its arguments are read against (:func:`reference_context`), that of *source_dir* alone where none is given.

    Refused, naming the analysis: a file whose checksum differs from a ``digest`` the table declares.
    """
    from tvbo import export

    name, table = analysis_name(analysis), _slot(analysis, "table")
    for algorithm, declared in keyed_items(_slot(table, "digest"), "digest"):
        expected = str(getattr(declared, "value", declared))
        found = sha256 if sha256 and algorithm == "SHA-256" else table_digest(table, source_dir, algorithm)
        if found.lower() != expected.lower():
            raise ValueError(
                f"analysis {name!r}: {table_path(table, source_dir)} has {algorithm} {found}, and its table declares {expected}: the file is not the one the declaration was written for."
            )
    path = table_path(table, source_dir)
    key = _slot(table, "format")
    fmt = export.resolve(key) if key else export.resolve_by_extension(path.suffix)
    if fmt.importer is None:
        raise ValueError(f"analysis {name!r}: format {fmt.key!r} has no importer to read {path.name}.")
    refs = reference_context(source_dir=source_dir) if refs is None else refs
    read: dict[str, Any] = {}
    index: dict[int, dict] = defaultdict(dict)
    for var, dim, by in _table_indexes(table):
        index[id(var)][dim] = {
            **{slot: _slot(by, slot) for slot in TABLE_INDEX_SLOTS},
            "labels": _index_labels(_slot(by, "labels"), dim, f"analysis {name!r}, `index` of {dim!r}", refs, read),
        }
    variables = [
        {**{slot: _slot(var, slot) for slot in TABLE_VARIABLE_SLOTS}, "index": index[id(var)]}
        for _, var in keyed_items(_slot(table, "variables"), "variables")
    ]
    return export.load(fmt.key, path, variables=variables)


def _index_labels(ref, dim: str, where: str, refs: dict, read: dict):
    """The labels the reference *ref* carries for *dim*: the array's coordinate along *dim*, or along ``<dim>_i`` and ``<dim>_j`` where it has no *dim* and they agree, as a network layer's do, each axis found as a ``sel`` finds it (:func:`tvbo.data.dataref.resolve_dim`); ``None`` without a reference. The array is read for its labels alone (``labels``), so no mark a gather keeps of the values of its cells applies, against *refs* once per reference and kept in *read*, keyed by the reference's dump, for the other dims it labels. Refused, naming the array's axes: a reference with none of these axes, and one whose axis carries no coordinate or whose two axes are labelled differently, since the sheet would otherwise be labelled by position."""
    import numpy as np

    if ref is None:
        return None
    key = ref.model_dump_json()
    if key not in read:
        read[key] = _resolved(ref, where, labels=True, **refs)
    array = read[key]
    found = [_dref.resolve_dim(array, axis) for axis in (dim, f"{dim}_i", f"{dim}_j")]
    axes = found[:1] if found[0] in array.dims else [axis for axis in found[1:] if axis in array.dims]
    if not axes:
        raise ValueError(
            f"{where}: the reference carries no axis {dim!r} and has {array.ndim} axes {list(array.dims)}, so it gives no labels for {dim!r}; name an array that carries {dim!r}, or {dim}_i and {dim}_j."
        )
    bare = [axis for axis in axes if axis not in array.coords]
    if bare:
        raise ValueError(
            f"{where}: the reference's axis {bare[0]!r} carries no labels, so the sheet would be labelled by position; name an array whose {bare[0]!r} carries a coordinate."
        )
    labels = [array[axis].values for axis in axes]
    if any(not np.array_equal(labels[0], other) for other in labels[1:]):
        raise ValueError(
            f"{where}: the reference labels {axes[0]!r} and {axes[1]!r} differently, so it gives no one list of labels for {dim!r}."
        )
    return labels[0]


def dependencies(analysis, source_dir=None, targets=None) -> dict:
    """What this analysis consumes, read off its arguments' ``used:`` edges.

    Returns ``{"experiments": {...}, "analyses": {...}}`` — the ids/names that must have run before it. A literal argument contributes nothing, a stacked one every entry it stacks, and one reading a target quantity among *targets*, the study's ``targets:``, what that quantity's published side reads (:func:`analysis_refs`).

    An ``experiment:`` edge contributes BOTH the spelling the recipe used and its bare numeric id, because a recipe may write ``exp-3``, ``exp3`` or ``3`` for the same experiment while the runtime identifies it by ``{key, name, label, id}``. Keeping only the literal string makes every dotted spelling silently match nothing — an empty stale set reads exactly like a clean one.
    """
    exps: set[str] = set()
    anas: set[str] = set()
    for used in analysis_refs(analysis, targets):
        exp = _slot(used, "experiment")
        if exp is not None:
            exps.add(str(exp))
            eid = _dref.experiment_id(exp)
            if eid is not None:
                exps.add(eid)
        ana = _slot(used, "analysis")
        if ana is not None:
            anas.add(str(ana))
        iri = _slot(used, "iri")
        if iri is not None:
            eid = _dref.experiment_id(iri)
            if eid is not None:
                exps.add(str(eid))
    for _, net in networks_read(analysis, source_dir, targets).values():
        anas.update(net.referenced_analyses())
        for exp in net._referenced("experiment"):
            exps.update({exp, _dref.experiment_id(exp) or exp})
    return {"experiments": exps, "analyses": anas}


def reads_outside_study(analysis, targets=None) -> bool:
    """Whether a reference of *analysis* (:func:`analysis_refs`), a quantity's reading among *targets* included, reads what no experiment or analysis of its study makes: a cohort, a query, or an ``iri`` that names no experiment (a network layer, a curated entity, another tree's container); the edges :func:`dependencies` reads are the others."""
    for used in analysis_refs(analysis, targets):
        if _slot(used, "cohort") is not None or _slot(used, "query") is not None:
            return True
        iri = _slot(used, "iri")
        if iri is not None and _dref.experiment_id(iri) is None:
            return True
    return False


def used_cohorts(analysis, datasets, source_dir=None) -> dict:
    """The cohorts this analysis reads, each as its dataset and its members in declared order.

    Membership is part of what the analysis computes: a cohort mean over 93 subjects and over 1065 are different numbers under one declaration. This is what a container's staleness digest and its provenance record take the cohort from, so editing a cohort's members marks every analysis over it as needing a re-run.
    """
    from tvbo.data.cohort import cohort_members, find_cohort

    out: dict = {}
    for used in analysis_refs(analysis):
        cohort_id = _slot(used, "cohort")
        if cohort_id is None or str(cohort_id) in out:
            continue
        dataset, cohort = find_cohort(datasets, cohort_id)
        out[str(cohort_id)] = {
            "dataset": str(_slot(dataset, "dataset_id")),
            "members": cohort_members(dataset, cohort, source_dir),
        }
    for _, net in networks_read(analysis, source_dir).values():
        for cohort_id in net._referenced("cohort"):
            if cohort_id not in out:
                dataset, cohort = find_cohort(datasets, cohort_id)
                out[cohort_id] = {
                    "dataset": str(_slot(dataset, "dataset_id")),
                    "members": cohort_members(dataset, cohort, source_dir),
                }
    return out


def dependents_of(analyses, *, experiments=(), changed_analyses=(), source_dir=None, targets=None) -> list[str]:
    """Every analysis downstream of the given experiments or analyses, in declaration order.

    An analysis container records no link back to the run it was derived from, so re-running part of a study leaves each downstream container holding the PREVIOUS run's numbers with nothing to raise. This names the set to invalidate, and it must be transitive: the second-order analyses (a landscape built from a per-cell reduction, a correlation built from that) are exactly the ones a hand-written list forgets.

    The seed is either kind of node, because both partial-run modes exist: ``--experiment`` re-runs a simulation, ``--analysis`` re-runs a derivation, and what goes stale downstream is found by the same walk over the study's own ``used:`` edges, those the readings of its *targets* make among them (:func:`dependencies`). Analyses named in ``changed_analyses`` come back in the result — a caller that just ran them drops them.
    """
    wanted = {str(e) for e in experiments}
    stale = {str(a) for a in changed_analyses}
    names = [analysis_name(a) for a in as_list(analyses)]
    deps = {n: dependencies(a, source_dir, targets) for n, a in zip(names, as_list(analyses), strict=True)}
    changed = True
    while changed:
        changed = False
        for name in names:
            if name in stale:
                continue
            if deps[name]["experiments"] & wanted or deps[name]["analyses"] & stale:
                stale.add(name)
                changed = True
    return [n for n in names if n in stale]


def analysis_closure(analyses, names, exists, source_dir=None, targets=None) -> set[str]:
    """The named analyses plus the upstream ones that have no container yet.

    The upstream counterpart of :func:`dependents_of`, and it belongs beside it: both walk the study's ``used:`` edges, and a caller that needs one usually needs the other.

    Asking for an analysis by name means asking for it to be RE-derived, so its own inputs are left alone wherever they already exist — re-running them would be the whole study, which is what asking by name is an alternative to. An input that has never been produced is different: it cannot be read, so it is pulled in, and transitively, because the first missing container's own inputs may be missing too.

    Args:
        analyses: The study's declared analyses.
        names: The names asked for.
        exists: Predicate saying whether an analysis's container is already on disk.
        source_dir: The study's directory, against which a network file an analysis reads through is found.
        targets: The study's ``targets:``, whose quantities' readings are edges too (:func:`dependencies`).
    """
    by_name = {analysis_name(a): a for a in as_list(analyses)}
    needed, queue = set(names), list(names)
    while queue:
        for dep in dependencies(by_name[queue.pop()], source_dir, targets)["analyses"]:
            if dep in by_name and dep not in needed and not exists(dep):
                needed.add(dep)
                queue.append(dep)
    return needed


def _toposort(analyses, source_dir=None, targets=None) -> list:
    """Analyses in dependency order, declaration order breaking every tie.

    Also enforces the two things a name-keyed container makes structural: names are unique (two analyses sharing one would overwrite each other's result), and every ``used: {analysis: …}`` names one that exists. Raises on a cycle, listing the analyses left unresolved.
    """
    items = list(analyses)
    names = [analysis_name(a) for a in items]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(
            f"study `analyses:` reuse the name(s) {duplicates} — a name keys the "
            "analysis's result container, so duplicates would overwrite each other."
        )
    known = set(names)
    reads = {analysis_name(a): dependencies(a, source_dir, targets)["analyses"] for a in items}
    for a in items:
        missing = sorted(reads[analysis_name(a)] - known)
        if missing:
            raise KeyError(
                f"analysis {analysis_name(a)!r} sources {missing} through a `used: {{analysis: …}}`, "
                f"which this study does not declare (have {sorted(known)})."
            )

    pending = list(items)
    done: set[str] = set()
    ordered: list = []
    while pending:
        ready = [a for a in pending if reads[analysis_name(a)] <= done]
        if not ready:
            raise ValueError(
                "study `analyses:` have a circular `used:` dependency among "
                f"{sorted(analysis_name(a) for a in pending)} — an analysis cannot consume its "
                "own result, directly or through a chain."
            )
        for a in ready:
            ordered.append(a)
            done.add(analysis_name(a))
            pending.remove(a)
    return ordered


def schedule(analyses, source_dir=None, targets=None) -> tuple[list, list]:
    """Split the analyses into ``(before_experiments, after_experiments)``.

    An analysis that reads an experiment result runs after the experiments, and so does everything downstream of it, the readings of the study's *targets* its quantity references read among its edges (:func:`dependencies`). The rest run first, so an experiment's own parameter can source one through a ``used:``. Each list is topologically ordered.
    """
    ordered = _toposort(analyses, source_dir, targets)
    deferred: set[str] = set()
    for a in ordered:
        deps = dependencies(a, source_dir, targets)
        if deps["experiments"] or (deps["analyses"] & deferred):
            deferred.add(analysis_name(a))
    before = [a for a in ordered if analysis_name(a) not in deferred]
    after = [a for a in ordered if analysis_name(a) in deferred]
    return before, after


# --------------------------------------------------------------------------- execute


def _import_attr(module: str, attr: str, name: str):
    """``module.attr``, with an error that says how a study makes its code importable."""
    if not module or not attr:
        raise ValueError(f"analysis {name!r}: needs both `module` and `name` (got module={module!r}, name={attr!r}).")
    try:
        mod = importlib.import_module(module)
    except ImportError as e:
        raise ImportError(
            f"analysis {name!r}: cannot import module {module!r} ({e}). The study's code "
            "directory is put on the path when the recipe loads — check `code_source:`, "
            "or that the module sits in `code/` beside the recipe."
        ) from e
    obj = getattr(mod, attr, None)
    if obj is None:
        raise AttributeError(f"analysis {name!r}: {module} has no {attr!r}.")
    return obj


def render_inprocess(analysis, kwargs):
    """Renderer that performs the declared invocation in this interpreter.

    ``callable:`` calls the function with the resolved arguments. ``class_call:`` instantiates the class with its ``constructor_args`` afresh for every call and calls the instance with the resolved arguments, so an analysis carried by a class (a fitted estimator, a stateful reduction) declares the same way a monitor does. Every other form an analysis can declare (:data:`tvbo.datamodel.dialect.ANALYSIS_FORMS`) is refused by name rather than half-executed — ``function:`` and ``equation:`` describe a step inside an observation pipeline, whose inputs come from a running solve, not a container, equations and procedures over containers are lowered by the ``tvboptim`` renderer, and a ``table`` is converted by its importer.

    ``apply_on_dimension`` calls the invocation once per cell of the axes it names (:func:`_per_entry`), as the ``tvboptim`` renderer vmaps an equation over them.

    A declared ``execution.precision`` is honoured as that renderer honours it (:func:`_declared_precision`): the floating arguments are cast to it, their labels kept, and JAX computes at it during the calls, so a curated JAX function such as ``FCDMatrix`` gives the same values whatever precision the process runs at.

    It imposes no array library: whatever the declared code uses is what runs. The written container is xarray either way.
    """
    name = analysis_name(analysis)

    call = _slot(analysis, "callable")
    if _slot(call, "command") is not None:
        raise ValueError(f"analysis {name!r}: declares a `callable.command`, which `execution.backend: command` runs.")
    declared_call = _invoked_callable(analysis)
    if declared_call is None:
        from tvbo.datamodel.dialect import ANALYSIS_FORMS

        declared = [k for k in ANALYSIS_FORMS if _slot(analysis, k) is not None]
        raise ValueError(
            f"analysis {name!r}: declares "
            + (f"only `{declared[0]}:`" if declared else "no invocation")
            + ". An analysis over saved data needs a `callable:` (module + name) or a "
            "`class_call:`; the `function:`/`equation:` forms belong to an observation "
            "pipeline, which is evaluated inside a run, and an `equation:` or `procedure:` "
            "over saved data is rendered by `execution.backend: tvboptim`."
        )
    invoked, is_class = declared_call
    if is_class:
        ctor = {
            key: _slot(a, "value")
            for key, a in _arg_items(_slot(_slot(analysis, "class_call"), "constructor_args"), "constructor_args")
        }

        def invoke(**call_kwargs):
            return invoked(**ctor)(**call_kwargs)
    else:
        invoke = invoked
        if not callable(invoke):
            raise TypeError(f"analysis {name!r}: {_slot(call, 'name')} is not callable.")
    precision, at_precision = _declared_precision(_slot(analysis, "execution"))
    kwargs = {k: _floats_as(v, precision) for k, v in kwargs.items()}
    mapped = _mapped_axes(analysis)
    with at_precision:
        return _per_entry(analysis, invoke, kwargs, mapped) if mapped else invoke(**kwargs)


def _per_entry(analysis, invoke, kwargs: dict, mapped: list):
    """*invoke* called once per cell of the axes *mapped*, every combination of their entries, on the arguments :func:`_entries` cuts for that cell, the results stacked along *mapped* in the order named (:func:`_stacked_results`); an axis no argument labels stays unlabelled."""
    calls, labels, unlabelled = _entries(analysis, kwargs, mapped)
    results = [invoke(**call) for call in calls]
    return {key: value.drop_vars(unlabelled) for key, value in _stacked_results(analysis, results, labels).items()}


def _entries(analysis, kwargs: dict, mapped: list) -> tuple:
    """``(calls, labels, unlabelled)``: the arguments *kwargs* of *analysis* at each cell of the axes *mapped*, every combination of their entries, each argument taken at that cell along the mapped axes it carries and whole along every other, cut as the cell is reached; the labels of each mapped axis, its size where no argument labels it; and the mapped axes no argument labels. With no axis *mapped* the one call takes *kwargs* as they are.

    The arguments that carry one axis must label it alike, or hold as many entries along it where none labels it, since their entries are paired by position along it (:func:`_carriers`); arguments laid out by label first (``join``) satisfy that. An argument read from a container whose cells were padded onto one grid reaches each call trimmed to what its cell holds, its padding along the axes the analysis's function skips it along left as NaN (:func:`_cut`), and timing records of different machine classes are refused across the arguments of one call (:func:`_arguments_on_one_machine`).
    """
    carriers = _carriers(analysis, kwargs, mapped)
    firsts = {d: next(iter(carriers[d].values())) for d in mapped}
    skipped = _skipped_axes(analysis)

    def at(cell):
        cut = {
            k: _cut(v, entry, skipped) if (entry := {d: i for d, i in cell.items() if k in carriers[d]}) else v
            for k, v in kwargs.items()
        }
        labels = {d: firsts[d][d].values[i] if d in firsts[d].coords else i for d, i in cell.items()}
        _arguments_on_one_machine(analysis, cut, f" at {', '.join(f'{d} = {label}' for d, label in labels.items())}")
        return cut

    sizes = [range(firsts[d].sizes[d]) for d in mapped]
    calls = (at(dict(zip(mapped, cell, strict=True))) for cell in itertools.product(*sizes))
    labels = {d: firsts[d][d].values if d in firsts[d].coords else size for d, size in zip(mapped, sizes, strict=True)}
    return calls, labels, [d for d in mapped if d not in firsts[d].coords]


def _cut(value, entry: Mapping, skipped: list):
    """*value* at the cell *entry* gives its position on (``{axis: index}``), trimmed to what that cell holds where its container padded its cells onto one grid, its padding along the axes *skipped* left as NaN, and a timing record whose cells name their machines read on that cell's (:func:`tvbo.data.dataref.trim_to_cell`), the coordinates the cut leaves scalar dropped. An axis without labels is cut at its positions, its labels as a selection reads them (:func:`tvbo.data.dataref.index_bare_axes`), so a cell of it that never wrote *value* is found by the record that names it so."""
    value = _dref.index_bare_axes(value, entry)
    scalar = [name for name, coord in value.coords.items() if coord.dims and set(coord.dims) <= set(entry)]
    return _dref.trim_to_cell(value.isel(entry), skipped=skipped).drop_vars(scalar, errors="ignore")


def _mapped_axes(analysis) -> list[str]:
    """The axes ``apply_on_dimension`` names, as the containers name them: a swept parameter by its whole path."""
    return [str(d) for d in as_list(_slot(analysis, "apply_on_dimension"))]


def _skipped_axes(analysis) -> list[str]:
    """The axes along which the analysis's function skips the padding of cells itself, as its ``skips_padding_along`` names them, less the axes the analysis maps over, whose cells reach each call one at a time, trimmed (:func:`_per_entry`).

    An entry naming an argument the function is handed, the analysis's own or else one of the curated function whose call it makes (:func:`_own_curated_entry`), stands for the axis name its ``value`` writes; any other entry is an axis name, which an argument has to carry (:func:`_kwargs_of`).

    Refused, naming the analysis: an entry naming an argument whose text its ``value`` does not write, one read through ``used:``, swept or left to the callable's default, since the axis would be known only once the argument is read.
    """
    from tvbo.run.workflow import extract_axes

    declared = [str(entry) for entry in as_list(_slot(analysis, "skips_padding_along"))]
    if not declared:
        return []
    curated = _arg_items((_own_curated_entry(analysis) or {}).get("arguments"))
    arguments = {**dict(curated), **dict(_arg_items(_slot(analysis, "arguments")))}
    swept = {axis.parameter for axis in extract_axes(analysis)}
    mapped = _mapped_axes(analysis)
    axes = []
    for entry in declared:
        if entry in arguments:
            text = _slot(arguments[entry], "value")
            if not isinstance(text, str) or f"arguments.{entry}" in swept:
                raise ValueError(
                    f"analysis {analysis_name(analysis)!r}: `skips_padding_along` names the argument {entry!r}, whose `value` writes no axis name{' every cell shares, since it is swept' if isinstance(text, str) else ''}, so the axis its function skips the padding along is known only once it is read. Write the axis name as its `value`."
                )
            entry = text
        if entry not in mapped:
            axes.append(entry)
    return axes


def _carriers(analysis, kwargs: dict, dims: list) -> dict:
    """``{dim: {argument: array}}``, the arguments carrying each of the mapped axes *dims*. Refused, naming the analysis: an axis no argument carries, and one the arguments do not label alike (:func:`tvbo.codegen.dims.labels_agree`), since their entries would be paired by position."""
    from tvbo.codegen.dims import labels_agree

    name = analysis_name(analysis)
    out = {dim: {k: v for k, v in kwargs.items() if dim in _labelled(v)[0]} for dim in dims}
    missing = [dim for dim in dims if not out[dim]]
    if missing:
        raise ValueError(
            f"analysis {name!r}: `apply_on_dimension: {', '.join(missing)}` names {'an axis' if len(missing) == 1 else 'axes'} no argument carries "
            f"(they carry {sorted({d for v in kwargs.values() for d in _labelled(v)[0]})}). A mapped axis must exist on at least one input."
        )
    for dim, carriers in out.items():
        if not labels_agree(carriers.values(), dim):
            raise ValueError(
                f"analysis {name!r}: the arguments {sorted(carriers)} carry `apply_on_dimension: {dim}` with different labels or lengths, so their entries would be paired by position. Lay them out on one set of labels with `join` first."
            )
    return out


class _Overlay:
    """An analysis read through *overrides*: a slot they name reads from them, every other slot from the analysis, for one cell of a sweep over curated functions (:func:`_curated_cells`), one step of a ``procedure`` or an ``environment`` located."""

    def __init__(self, analysis, **overrides):
        self._analysis, self._overrides = analysis, overrides

    def __getattr__(self, key):
        return self._overrides[key] if key in self._overrides else _slot(self._analysis, key)


def _stacked_results(analysis, results: list, axes: Mapping):
    """One renderer result per cell of the product of *axes* (``{dim: labels}``, the last axis varying fastest), as a mapping of each output to its array, which leads with those axes, each labelled by its labels.

    Each result is first read as the container would store it (:func:`_as_dataset`, with the analysis's declared ``dims`` minus *axes*), so a mapping, a table, a labelled array and a bare one are stacked alike, keyed as they would be stored. The outputs are handed back by name rather than as one ``Dataset``, which could not hold an output beside an axis of its name, such as a test's ``statistic`` mapped over the ``statistic`` a sweep of reductions lies on; the container keeps the two apart as ``observation__statistic`` and ``statistic``.
    """
    name = analysis_name(analysis)
    dims = [str(d) for d in as_list(_slot(analysis, "dims")) if str(d) not in axes]
    stacked = _product_grid([_as_dataset(name, produced, dims) for produced in results], axes, f"analysis {name!r}")
    return {str(key)[len("observation__") :]: stacked[key] for key in stacked.data_vars}


def _product_grid(cells: list, axes: Mapping, where: str):
    """*cells*, datasets that are the results of one computation at each cell of the product of *axes* (``{dim: labels}``, the last axis varying fastest), as one grid that leads with *axes*, each labelled by its labels in the order given: padded (:func:`_padded_cells`), joined by label along any axis they label, keeping the attributes every cell gives alike (:func:`tvbo.data.dataref.joined_attrs`), a coordinate they give different values kept along the axes of *axes* it differs along, and recording what each cell held (:func:`tvbo.data.types.recorded_extents`).

    *cells* is emptied once they are padded, so the grid holds each cell only until it is joined, at its peak about twice the grid.
    """
    import xarray as xr

    from tvbo.data.types import recorded_extents

    padded, extents, machines = _padded_cells(cells, list(axes), list(itertools.product(*axes.values())), where)
    cells.clear()
    for dim, labels in reversed(list(axes.items())):
        index = xr.DataArray(list(labels), dims=dim, name=dim)
        padded = [
            xr.concat(padded[i : i + len(index)], dim=index, join="outer", combine_attrs=_dref.joined_attrs)
            for i in range(0, len(padded), len(index))
        ]
    (grid,) = padded
    positions = _grid_positions({dim: len(labels) for dim, labels in axes.items()})
    return _dref.with_cell_machines(recorded_extents(grid, extents, positions), machines, positions)


def _grid_positions(sizes: Mapping) -> list[dict]:
    """The position (``{axis: index}``) of each cell of the grid of *sizes* (``{axis: length}``), the last axis varying fastest."""
    return [dict(zip(sizes, point, strict=True)) for point in itertools.product(*(range(n) for n in sizes.values()))]


BY_POSITION = "by_position_on"
"""The attribute :func:`_padded_cells` gives the labels of an axis it lays out by position, naming the dim (``<axis>_index``) they lie along, by which :func:`_on_own_labels` puts a cell back on its labels."""


def _padded(objs: list, dims: list, points: list[tuple], where: str) -> list:
    """*objs*, labelled arrays or datasets each laid out at its entry of *points*, its values on *dims*, with every axis none of them carries a coordinate for padded at its end to the longest it is in any of them, NaN filling the gap and an integer or boolean variable that is padded becoming floating point.

    Any labelled axis keeps its coordinate, for the caller to join by label. An axis some of them carry a coordinate for and others do not is refused, naming the entries that do not, since their values could be matched neither by label nor by position.
    """
    for d in dict.fromkeys(d for o in objs for d in o.dims):
        missing = [point for o, point in zip(objs, points, strict=True) if d in o.dims and d not in o.coords]
        if missing and any(d in o.coords for o in objs):
            entries = "; ".join(", ".join(f"{k}={v}" for k, v in zip(dims, point, strict=True)) for point in missing)
            raise ValueError(
                f"{where}: {d!r} carries a coordinate on some entries and not on those at {entries}, so their values could be matched neither by label nor by position."
            )
    bare = {d for o in objs for d in o.dims if not any(d in p.coords for p in objs)}
    longest = {d: max(o.sizes.get(d, 0) for o in objs) for d in bare}
    return [_pad_end(o, {d: longest[d] - o.sizes[d] for d in bare if o.sizes.get(d, longest[d]) < longest[d]}) for o in objs]


def _padded_cells(cells: list, dims: list, points: list[tuple], where: str) -> tuple:
    """``(padded, extents, machines)``: *cells*, datasets that are the results of one computation at different settings, padded as :func:`_padded` pads them once the records of their own padding are taken off, what each held before, those records included (:func:`tvbo.data.types.cell_extents`), and the machine each one's timing record names where they name more than one class, taken off the record (:func:`tvbo.data.dataref.machines_apart`), for the grid they are joined into to record (:func:`tvbo.data.types.recorded_extents`, :func:`tvbo.data.dataref.with_cell_machines`), so a result computed per cell from timings of different machines is not attributed to the first cell's.

    An axis they all label with floating-point numbers that differ as sets from cell to cell is a grid each cell samples at its own setting, such as the frequencies of spectra swept over their sampling rate. It is laid out by position on the axis ``<axis>_index``, padded the same way, and its labels stay the coordinate ``<axis>`` along it, marked :data:`BY_POSITION`, so the cells take the room of their own values and never of the union of their labels, and a selection on ``<axis>`` reads the labels of the cell it is made in.
    """
    import numpy as np

    from tvbo.data.types import cell_extents

    axes = list(dict.fromkeys(d for o in cells for d in o.dims))
    grids = [d for d in axes if all(o[d].dtype.kind == "f" for o in cells if d in o.coords)]
    unlike = [
        d
        for d in grids
        if all(d in o.coords for o in cells if d in o.dims)
        and len({np.unique(o[d].values).tobytes() for o in cells if d in o.dims}) > 1
    ]
    clash = sorted({f"{d}_index" for d in unlike} & {str(n) for o in cells for n in (*o.dims, *o.coords)})
    if clash:
        raise ValueError(
            f"{where}: lays its cells' {', '.join(repr(c.removesuffix('_index')) for c in clash)} out by position on {', '.join(map(repr, clash))}, a name a cell already holds; rename it."
        )
    cells = [o.swap_dims({d: f"{d}_index" for d in unlike if d in o.dims}) for o in cells]
    cells = [
        o.assign_coords({d: o[d].assign_attrs({BY_POSITION: f"{d}_index"}) for d in unlike if d in o.coords}) for o in cells
    ]
    cells = [o.copy() for o in cells]
    machines = _dref.machines_apart([list(o.data_vars.values()) for o in cells])
    cells, extents = cell_extents(cells)
    return _padded(cells, dims, points, where), extents, machines


def _on_own_labels(cell):
    """*cell*, read out of a grid :func:`_padded_cells` laid out, with each axis it laid out by position (the labels it marked :data:`BY_POSITION`) back on its labels and the padding at its end dropped, as the cell was computed."""
    import numpy as np

    for labels in [str(c) for c in cell.coords if BY_POSITION in cell[c].attrs]:
        index = cell[labels].attrs[BY_POSITION]
        cell = cell.isel({index: ~np.isnan(cell[labels].values)}).swap_dims({index: labels})
        del cell[labels].attrs[BY_POSITION]
    return cell


def _pad_end(obj, short: dict):
    """*obj* padded with NaN at the end of each axis in *short* by its count, an integer or boolean variable on one of them becoming floating point."""
    if not short:
        return obj

    def floats(v):
        return v.astype(float) if v.dtype.kind in "biu" and set(v.dims) & set(short) else v

    obj = obj.map(floats) if hasattr(obj, "data_vars") else floats(obj)
    return obj.pad({d: (0, n) for d, n in short.items()})


def _labelled(value):
    """``(dims, array)`` for a labelled input, or ``((), value)`` for a scalar/bare array."""
    dims = tuple(getattr(value, "dims", ()) or ())
    return dims, (value.values if dims else value)


_EXPRESSION_NAMESPACES = {
    "jax": lambda: {"jnp": __import__("jax.numpy", fromlist=["numpy"]), "jsp": __import__("jax.scipy", fromlist=["scipy"])},
    "numpy": lambda: {"np": __import__("numpy"), "numpy": __import__("numpy")},
}
"""Backend name -> the module bindings its printer's output expects at call time.

A printer and the namespace its code runs in are one choice, not two: printing ``numpy.tanh`` into a scope holding only ``jnp`` compiles fine and raises ``NameError`` on the first call, so the pair is registered together and an unknown *fmt* is refused here rather than at the call site.
"""


def _expression_fn(analysis, names, constants, fmt="jax", dims=None):
    """Compile the declared ``equation:`` into a function of *names*, for backend *fmt*, with each ``(name, value)`` of *constants* bound in as its number: ``(function, printed source, parsed expression)``.

    The RHS is parsed against the same vocabulary a streaming reducer uses — tvbo's array functions plus one symbol per declared argument — and printed by the *fmt* printer (:func:`_lowered`), so the one declaration lowers to whichever backend renders it. Nothing about the analysis is hard-coded here; the recipe is the data. *dims* gives the axes each argument carries as the expression reads it, so an axis argument may be a name (``median(x, time)``), and operands are combined by those names (:func:`tvbo.codegen.dims.broadcast_by_name`); an argument it does not name is a scalar.
    """
    name = analysis_name(analysis)
    rhs = _slot(_slot(analysis, "equation"), "rhs")
    if rhs is None:
        raise ValueError(f"analysis {name!r}: `equation:` needs an `rhs`.")
    if str(fmt) not in _EXPRESSION_NAMESPACES:
        raise ValueError(
            f"analysis {name!r}: no expression namespace registered for {fmt!r} "
            f"(known: {sorted(_EXPRESSION_NAMESPACES)}). Register the printer's module "
            "bindings alongside it, or render the analysis on a backend that is."
        )
    axes = tuple((key, tuple(value)) for key, value in (dims or {}).items())
    try:
        return _lowered(str(rhs), tuple(names), str(fmt), tuple(constants), axes)
    except ValueError as error:
        raise ValueError(f"analysis {name!r}: {error}") from None


@functools.lru_cache(maxsize=256)
def _lowered(
    rhs: str,
    names: tuple[str, ...],
    fmt: str,
    constants: tuple[tuple[str, int | float | str], ...],
    dims: tuple[tuple[str, tuple[str, ...]], ...] = (),
):
    """``(function, source, expression)`` of the expression *rhs* over *names*, printed for *fmt*, with each ``(name, value)`` of *constants* bound in as its integer, as an observation step binds a literal argument, as its float, printed to the 17 digits that give it back exactly, or as its text where it stands in an axis or a name position (:func:`tvbo.codegen.dims.text_arguments`), text anywhere else being refused by name, and each ``(name, axes)`` of *dims* the axes that argument carries, so the printer resolves an axis named in the expression.

    One function object per expression, constants and axes, so ``jax.jit``, whose trace and compile cache is keyed on it, compiles an analysis on one device once however many cells of a sweep call it with new values of its traced arguments (:func:`_jitted`); a new value of a constant is a new program.
    """
    import sympy as sp

    from tvbo.codegen.code import get_printer
    from tvbo.codegen.dims import broadcast_by_name, text_arguments

    axis_names = {a for _, axes in dims for a in axes}
    texts = {n: v for n, v in constants if isinstance(v, str)}
    literals = {n: sp.Integer(v) if isinstance(v, int) else sp.Float(v, 17) for n, v in constants if n not in texts}
    expr = _parse(rhs, (*axis_names, *names, *texts), literals)
    bound, elsewhere = text_arguments(expr, texts)
    if elsewhere:
        n = sorted(elsewhere)[0]
        raise ValueError(
            f"argument {n!r} is the text {texts[n]!r}, which an equation reads only where it stands in an axis or a name position, as `median(x, axis)` or the `scaling` of `welch`; give a number or an array here."
        )
    expr = broadcast_by_name(
        expr.xreplace({sp.Symbol(n): b for n, b in bound.items()}), {**dict.fromkeys(names, ()), **dict(dims)}
    )
    printer = get_printer(fmt)
    printer.dims_env = dict(dims)
    src = printer.doprint(expr)
    ns: dict = {}
    exec(f"def _analysis({', '.join(names)}):\n    return {src}\n", _EXPRESSION_NAMESPACES[fmt](), ns)
    return ns["_analysis"], src, expr


def _parse(rhs: str, symbols, literals=None, evaluate=True):
    """The expression *rhs* parsed against tvbo's array functions, ``pi`` and one symbol per name of *symbols*, each name of *literals* standing for its value; as written, with every name it holds, unless *evaluate*."""
    import sympy as sp

    from tvbo.parse.expression import ARRAY_FUNCTIONS, array_syntax
    from tvbo.parse.text import sympify

    return sympify(
        array_syntax(rhs),
        locals={**ARRAY_FUNCTIONS, "pi": sp.pi, **{n: sp.Symbol(n) for n in symbols}, **(literals or {})},
        evaluate=evaluate,
    )


@functools.lru_cache(maxsize=256)
def _fixed_positions(rhs: str, symbols: tuple[str, ...], floats: frozenset[str]) -> dict:
    """Each of the arguments *floats* that stands where the generated code of *rhs* needs a fixed value, to the type it takes there and the primitive it stands in (:func:`tvbo.codegen.dims.fixed_arguments`), *rhs* parsed over *symbols*."""
    from tvbo.codegen.dims import fixed_arguments

    return fixed_arguments(_parse(rhs, symbols), floats)


def _fixed_floats(analysis, kwargs, floats: dict) -> dict:
    """Each 0-d float argument of *floats* (name to value) that stands where the generated code of the equation of *analysis* needs a fixed value (:func:`_fixed_positions`), as the integer that position takes, its value being whole, or as its float.

    Raises:
        ValueError: An argument stands where an integer is needed and its value is no whole number, naming it and the primitive.
    """
    if not floats:
        return {}
    symbols = tuple(sorted({*kwargs, *(str(d) for v in kwargs.values() for d in _labelled(v)[0])}))
    fixed = _fixed_positions(str(_slot(_slot(analysis, "equation"), "rhs")), symbols, frozenset(floats))
    bound = {}
    for key, (kind, primitive) in fixed.items():
        value = float(floats[key])
        if kind is int and not value.is_integer():
            raise ValueError(
                f"analysis {analysis_name(analysis)!r}: argument {key!r} is {value!r}, and it stands where `{primitive}` takes an integer fixed when the code is generated, a length, count, position or flag; give a whole number."
            )
        bound[key] = int(value) if kind is int else value
    return bound


@functools.lru_cache(maxsize=256)
def _jitted(fn, in_axes: tuple):
    """*fn* under ``jax.jit``, mapped over every mapped axis (:func:`_vmapped`): one wrapper per function and mapping, so its compiled executable is reused by every call with the same shapes. Bounded, since each entry holds its executables for as long as it is cached."""
    import jax

    return jax.jit(_vmapped(fn, in_axes))


def _vmapped(fn, in_axes: tuple):
    """*fn* under one ``jax.vmap`` per entry of *in_axes*, the first outermost, each entry the ``in_axes`` of one mapped axis: ``0`` for an argument that carries it, leading the axes it has left there, and ``None`` for one that lacks it, which is broadcast rather than copied."""
    import jax

    for axes in reversed(in_axes):
        fn = jax.vmap(fn, in_axes=axes)
    return fn


def _held(value, inner) -> tuple:
    """The axes of the *inner* axes the argument *value* carries, in their order: the axes it holds as the expression reads it (:func:`_aligned`)."""
    return tuple(d for d in inner if d in _labelled(value)[0])


def _labelled_axes(kwargs, names, inner) -> dict:
    """Each argument's axes as the expression reads them (:func:`_held`), each labelled by the argument's own coordinate values, :class:`tvbo.codegen.dims.Unlabelled` where the argument carries none; none for a scalar, and unknown for a bare array."""
    import numpy as np

    from tvbo.codegen.dims import Unlabelled

    def labels(value, d):
        return value.coords[d].values if d in value.coords else Unlabelled(value.sizes[d])

    def axes(value):
        if _labelled(value)[0]:
            return tuple((d, labels(value, d)) for d in _held(value, inner))
        return () if np.ndim(value) == 0 else None

    return {key: axes(kwargs[key]) for key in names}


def _aligned(value, arg_dims, dims):
    """One argument as an array with its own axes in the expression's axis order *dims*, the mapped axes first.

    The containers the arguments come from are keyed, so two inputs may carry the same axes in different orders — ``(node, time)`` and ``(time, node)`` are the same data. Each argument keeps only the axes it carries, in the order of *dims*, and the expression combines its operands by those names (:func:`tvbo.codegen.dims.broadcast_by_name`), never by position, so a per-node vector meets a ``(node, time)`` array on its node axis whether or not a reduction came between.
    """
    import numpy as np

    return np.asarray(value.transpose(*(d for d in dims if d in arg_dims)).values)


def cell_value(declared, value, axis):
    """*value*, a cell of the sweep *axis* as the axis lists it or a ``--pin`` gives it, as the argument declared with the literal *declared* takes it: a whole number as an int where the axis is an integer one for the argument, since an integer argument is bound into the program (:func:`render_tvboptim`), any other number as a float, so that every cell of an axis takes one type however its pin is spelled, and a string unchanged. The declaration decides where it is a number: an integer *declared* makes the axis an integer one where every value it lists is whole, a float one never; where *declared* is no number, the axis is an integer one where every value it lists is an integer (:func:`tvbo.utils.is_int`, :func:`tvbo.run.workflow._axis_values`)."""
    if not isinstance(value, numbers.Real):
        return value
    if is_int(declared):
        integer = all(float(v).is_integer() for v in axis.values)
    else:
        integer = not isinstance(declared, numbers.Real) and all(map(is_int, axis.values))
    return int(value) if integer and float(value).is_integer() else float(value)


_FLATTENED = {"ravel": None, "take": 2, "argmin": 1, "argmax": 1}
"""The functions that number the entries of an array along all its axes in turn, with the number of arguments they do so at where one more names an axis."""

_ORDER_FREE = {"sort", "sum", "mean", "median", "std", "var", "min", "max", "amin", "amax", "quantile", "percentile"}
"""The functions whose value does not depend on the order in which an array's entries are numbered."""


def _refuse_relaid(analysis, kwargs, mapped: list, lane: tuple) -> None:
    """Refuse an equation of *analysis* that numbers the entries of an operand in turn (:data:`_FLATTENED`) while an argument outside that operand decides the order *lane* its axes are laid in: the numbers would then mean other entries than the ones the operand's own arguments give. Where the numbering goes into a function that does not depend on it (:data:`_ORDER_FREE`), it is no matter."""
    import sympy as sp

    symbols = tuple(sorted({*kwargs, *(str(d) for v in kwargs.values() for d in _labelled(v)[0])}))
    expr = _parse(str(_slot(_slot(analysis, "equation"), "rhs")), symbols, evaluate=False)

    def numbers(call):
        return isinstance(call, sp.Function) and _FLATTENED.get(call.func.__name__, 0) in (None, len(call.args))

    expr = expr.replace(
        lambda e: getattr(e.func, "__name__", "") in _ORDER_FREE and numbers(e.args[0]), lambda *_: sp.Integer(0)
    )
    numbered = {call.args[0] for call in expr.atoms(sp.Function) if numbers(call) and not numbers(call.args[0])}
    for operand in sorted(numbered, key=str):
        inside = {key: value for key, value in kwargs.items() if sp.Symbol(key) in operand.free_symbols}
        own = tuple(d for d in _elementwise_dims(inside, []) if d not in mapped)
        if own != (laid := tuple(d for d in lane if d in own)):
            raise ValueError(
                f"analysis {analysis_name(analysis)!r}: the equation numbers the entries of `{operand}` in turn, whose own axes are {list(own)}, but another argument, declared before, names them in the order {list(laid)}, in which they are laid. "
                "Declare the arguments of the operand first, or number its entries in a step of its own."
            )


def _elementwise_dims(kwargs, mapped: list) -> tuple:
    """Axis names an elementwise expression over *kwargs* produces, the mapped axes first, in the order named.

    Order is first-mention across the labelled inputs, which is what makes the derivation reproducible from the recipe rather than from any one input's storage layout.
    """
    order = dict.fromkeys(d for value in kwargs.values() for d in _labelled(value)[0])
    return (*mapped, *(d for d in order if d not in mapped))


def _pin_accelerator(execution) -> None:
    """Pin JAX to the declared ``execution.accelerator``, or say why it could not be.

    Effective only before JAX initialises, which is why it is attempted here rather than at import: an analyses-only run touches JAX for the first time in this renderer, so the declaration still lands. Once JAX is up the platform is fixed for the process and the declaration cannot be honoured retroactively — that is reported, not silently dropped, because the analysis then ran somewhere it did not ask for.
    """
    from tvbo.templates.tvboptim.utils import jax_platform

    declared = str(_slot(execution, "accelerator", "auto") or "auto").strip().lower()
    if declared == "auto":
        return
    if "jax" not in sys.modules:
        os.environ.setdefault("JAX_PLATFORMS", jax_platform(declared))
        return

    import jax

    live = {str(getattr(d, "platform", "")).lower() for d in jax.devices()}
    if declared not in live:
        logger.warning(
            "execution.accelerator=%r cannot be applied: JAX is already initialised on %s. "
            "The platform is process-wide and fixed at first import — set JAX_PLATFORMS=%s "
            "in the environment to run this analysis on %s.",
            declared,
            sorted(live) or ["an unknown platform"],
            jax_platform(declared),
            declared,
        )


def _declared_precision(execution):
    """``(dtype, context)`` for the declared ``execution.precision``: the floating type the arguments are cast to and a context in which JAX computes at it.

    JAX computes in 32 bits unless told otherwise and keeps a 32-bit input 32-bit even then, so honouring the declaration takes both. An ``execution`` block that names no precision takes the schema's default, ``float64``; only an analysis with no ``execution`` block at all keeps its arguments' stored type and JAX's process setting.
    """
    import contextlib

    import numpy as np

    declared = _slot(execution, "precision")
    declared = str(getattr(declared, "text", declared) or "").strip().lower()
    if not declared:
        return None, contextlib.nullcontext()
    from tvbo.utils.jax_precision import enable_x64

    dtype = np.dtype(declared)
    return dtype, enable_x64(dtype.itemsize == 8)


def _floats_as(value, dtype):
    """*value* cast to *dtype* where it is a floating array, labelled or not, and *dtype* is given; anything else as it is."""
    floating = dtype is not None and getattr(getattr(value, "dtype", None), "kind", None) == "f"
    return value.astype(dtype, copy=False) if floating else value


def _device_plan(analysis, n_items, per_lane_bytes):
    """``(n_pmap, n_vmap)`` for the first mapped axis — how many shards, how wide each batch.

    ``n_workers`` is the shard count, exactly as it is for an experiment: the devices the mapped axis spreads across. It is clamped to the devices that actually exist (and to the item count), and a shortfall is logged rather than raised — a recipe declaring 8 shards must still run on a one-device laptop, just not silently as if it had 8. ``batch_size`` is the per-device vmap width; unset means ``auto``, which resolves against the same per-cell memory budget an exploration's ``n_parallel: auto`` uses. The live batch is ``n_pmap x n_vmap`` lanes in whatever RAM those devices share, which is what :func:`shared_ram_device_count` accounts for on host-replicated CPU devices.
    """
    import jax

    from tvbo.templates.tvboptim.callbacks import resolve_n_vmap, shared_ram_device_count

    execution = _slot(analysis, "execution")
    workers = max(1, int(_slot(execution, "n_workers", 1) or 1))
    n_pmap = max(1, min(workers, jax.local_device_count(), int(n_items)))
    if workers > n_pmap:
        logger.warning(
            "analysis %r declares execution.n_workers=%d but only %d device(s) and %d item(s) "
            "are available; sharding the %r axis %d ways.",
            analysis_name(analysis),
            workers,
            jax.local_device_count(),
            int(n_items),
            ", ".join(_mapped_axes(analysis)),
            n_pmap,
        )
    per_shard = -(-int(n_items) // n_pmap)
    spec = _slot(execution, "batch_size") or "auto"
    n_vmap = resolve_n_vmap(spec, per_shard, per_lane_bytes, n_pmap=shared_ram_device_count())
    return n_pmap, max(1, min(int(n_vmap), per_shard))


def _map_over(analysis, fn, names, args, in_axes, mapped):
    """Evaluate *fn* over every cell of the mapped axes *mapped*, each axis' *in_axes* those of :func:`_vmapped`, honouring ``execution``.

    One device by default (``jax.vmap`` under ``jit``, one per axis). When the analysis declares ``n_workers`` or ``batch_size``, the first axis instead runs through tvboptim's own :class:`ParallelExecution` — the pmap-of-``lax.map`` an experiment's grid runs on — each of its lanes vmapped over the others, so a cohort-sized analysis spreads across devices and chunks within one instead of holding every lane at once. Reusing that path rather than re-deriving it is what keeps the padding, shard reshape and trim identical to an experiment's.

    Parallelism is declared, never inferred: an analysis with no ``execution`` block takes the single-device path and produces the same array it always did. Only that path reuses one compiled executable across calls (:func:`_jitted`); a ``ParallelExecution`` compiles for each call, so each cell of a sweep compiles anew there.
    """
    import numpy as np

    execution = _slot(analysis, "execution")
    workers = max(1, int(_slot(execution, "n_workers", 1) or 1))
    batch = _slot(execution, "batch_size")

    if not mapped or (workers <= 1 and batch is None):
        if not mapped and (workers > 1 or batch is not None):
            logger.warning(
                "analysis %r declares execution.n_workers/batch_size but no "
                "`apply_on_dimension:` — there is no axis to shard, so the expression "
                "is evaluated whole.",
                analysis_name(analysis),
            )
        return np.asarray(_jitted(fn, in_axes)(*args))

    from tvboptim.execution import ParallelExecution
    from tvboptim.types.spaces import DataAxis, Space

    from tvbo.templates.tvboptim.callbacks import estimate_per_cell_bytes

    outer, per_cell = in_axes[0], _vmapped(fn, in_axes[1:])
    n_items = int(args[outer.index(0)].shape[0])
    lane = tuple(a[0] if ax == 0 else a for a, ax in zip(args, outer, strict=True))
    per_lane = estimate_per_cell_bytes(lambda one: per_cell(*one), lane) if batch is None else None
    n_pmap, n_vmap = _device_plan(analysis, n_items, per_lane)

    space = Space(
        {n: (DataAxis(a) if ax == 0 else a) for n, a, ax in zip(names, args, outer, strict=True)},
        mode="zip",
    )
    logger.debug(
        "analysis %r: %d %r lanes over n_pmap=%d x n_vmap=%d (per-lane %s B)",
        analysis_name(analysis),
        n_items,
        mapped,
        n_pmap,
        n_vmap,
        per_lane,
    )
    result = ParallelExecution(
        lambda lane_state: per_cell(*(lane_state[n] for n in names)),
        space,
        n_vmap=n_vmap,
        n_pmap=n_pmap,
    ).run()
    sharded = np.asarray(result.results)
    return sharded.reshape((-1,) + sharded.shape[2:])[:n_items]


def render_tvboptim(analysis, kwargs):
    """Renderer that lowers a declarative ``equation:`` analysis to JAX and vmaps it.

    This is the metadata-native form: instead of pointing at arbitrary ``code/`` Python, the analysis states an expression over its named arguments and the axis to map it over, and tvbo emits the realization — so the framework, not the study, owns the parallelism. ``apply_on_dimension`` becomes one ``jax.vmap`` per axis it names, over that axis of every argument carrying it (arguments without it are broadcast, not copied per element), and ``aggregate`` reduces a named axis of the result.

    Output axes are followed by name and label through the expression (:func:`tvbo.codegen.dims.expression_axes`): ``apply_on_dimension`` first, then the axes the expression leaves, minus ``aggregate.over``, so a primitive that names what it keeps, as ``welch`` puts ``frequency`` in place of the leading axis, needs no help, and a slice keeps the coordinates of the entries it keeps (:func:`_coordinates`). An expression whose axes cannot be followed is read as ELEMENTWISE over the inputs' axes. Either is cross-checked against the result's rank, never read off its shape, and an expression that reshapes or reduces on its own (an outer product, a correlation) fails that check and must declare ``dims:``, which name the axes its expression does not tell; declared ``dims`` that name the axes it does tell otherwise, renamed or reordered, are refused.

    An integer argument, a literal or a 0-d integer array a ``used:`` reads, is a compile-time constant, bound into the expression as its number as an observation step binds a literal, since it may set the shape of the result (``WelchPSD``'s segment and FFT lengths), which a traced value cannot. So is a 0-d float that stands where the generated code needs a fixed value (:data:`tvbo.codegen.dims.FIXED_ARGUMENTS`): as the integer a length, count, position or flag takes, a float that is no whole number there being refused by name, and as its float where it decides which formula runs, as ``tukey``'s ``alpha``; a sweep over one compiles one kernel per value. Every other argument is traced, so the cells of a sweep over a gain share one compiled kernel. A 0-d float's exact value is still read where the result's axes are followed, as the frequencies a spectrum lies on (:func:`tvbo.codegen.dims._frequencies`), without being bound into the kernel.

    How that map is spread is declared too. By default it is one ``jit``-ed vmap on one device; ``execution.n_workers`` shards the first mapped axis across devices and ``execution.batch_size`` bounds how many lanes are live per device, both through the same tvboptim machinery an experiment's grid uses (see :func:`_map_over`).
    ``execution.accelerator`` pins the platform when JAX has not yet initialised.

    Host-only work stays host-only: a sparse eigensolve, a CIFTI read or a spin-permutation generator is not JAX-expressible and belongs on the ``inprocess`` renderer. This renderer refuses a ``callable:``/``class_call:`` analysis rather than silently jitting code that was never written to be traced.

    A ``procedure:`` is a sequence of such equations, each lowered here in turn (:func:`_render_procedure`).

    An argument whose cells along the mapped axes hold an axis at different extents (:func:`tvbo.data.dataref.carries_padding`) cannot be laid on one array with its cells without their padding, so the equation is then evaluated one cell at a time (:func:`_per_cell`).
    """
    if _slot(analysis, "procedure") is not None:
        return _render_procedure(analysis, kwargs)
    if _padded_arguments(kwargs):
        return _per_cell(analysis, kwargs)
    return _render_equation(analysis, kwargs)[0]


def _padded_arguments(kwargs: Mapping) -> bool:
    """Whether an argument of *kwargs* carries the marks of cells padded onto one grid or timed on different machine classes (:func:`tvbo.data.dataref.carries_padding`), on which :func:`render_tvboptim` evaluates an equation one cell at a time."""
    return any(_dref.carries_padding(value) for value in kwargs.values() if hasattr(value, "coords"))


def _per_cell(analysis, kwargs) -> dict:
    """The ``equation:`` of *analysis* evaluated once per cell of its mapped axes, each argument trimmed to its cell, and the results stacked as an in-process analysis's are (:func:`_per_entry`), shaped as the vectorised evaluation shapes them: each cell takes the declared ``dims`` but the mapped axes, and an ``aggregate`` over a mapped axis reduces the stacked cells, a read across them that reaches their padding refused (:func:`tvbo.data.dataref.trim_to_cell`), and so is one over an argument whose cells along that axis were timed on different machine classes (:func:`_refuse_machines_aggregated`)."""
    mapped = _mapped_axes(analysis)
    over, reduce = _aggregation(analysis)
    across = over in mapped
    _refuse_machines_aggregated(analysis, kwargs)
    declared = [d for d in as_list(_slot(analysis, "dims")) if str(d) not in mapped]
    view = _Overlay(
        analysis, apply_on_dimension=None, dims=declared or None, aggregate=None if across else _slot(analysis, "aggregate")
    )
    stacked = _per_entry(analysis, lambda **cell: _render_equation(view, cell)[0], kwargs, mapped)
    if not across or reduce is None:
        return stacked
    rest = [d for d in mapped if d != over]
    return {key: _dref.trim_to_cell(value, rest).reduce(reduce, dim=over) for key, value in stacked.items()}


def _refuse_machines_aggregated(analysis, kwargs: Mapping) -> None:
    """Refuse an argument of *kwargs* whose cells along the mapped axis the ``aggregate`` of *analysis* reduces were timed on different machine classes (:func:`tvbo.data.dataref.refuse_machines_along`), which :func:`_per_cell` would reduce together."""
    over, reduce = _aggregation(analysis)
    if over not in _mapped_axes(analysis) or reduce is None:
        return
    for key, value in kwargs.items():
        _dref.refuse_machines_along(
            value, over, f"analysis {analysis_name(analysis)!r}, argument {key!r}, aggregated over {over!r}"
        )


def _aggregation(analysis) -> tuple:
    """``(over, reduce)``: the axis the analysis's ``aggregate`` reduces, by the last part of its name, and the numpy reduction its ``type`` names, ``mean`` unless named; ``reduce`` is ``None`` for ``type: none``, which keeps the axis, and both are ``None`` without an ``aggregate.over``."""
    import numpy as np

    aggregate = _slot(analysis, "aggregate")
    over = _slot(aggregate, "over")
    if not over:
        return None, None
    how = str(_slot(aggregate, "type", "mean")).split(".")[-1]
    return str(over).split(".")[-1], None if how == "none" else getattr(np, how)


def _render_equation(analysis, kwargs) -> tuple:
    """The result of the ``equation:`` analysis :func:`render_tvboptim` renders, and whether its expression told the result's axes, so that none of them came from its declared ``dims``."""
    import numpy as np
    import sympy as sp
    import xarray as xr

    from tvbo.codegen.dims import expression_axes

    name = analysis_name(analysis)
    if _slot(analysis, "equation") is None:
        raise ValueError(
            f"analysis {name!r}: `execution.backend: tvboptim` renders the declarative "
            "`equation:` and `procedure:` forms. A `callable:` analysis is arbitrary Python, which this "
            "renderer will not trace — declare an `equation:`, or render it `inprocess`."
        )

    scalars = {key: np.asarray(v) for key, v in kwargs.items() if np.ndim(v) == 0}
    constants = (
        {k: int(a) for k, a in scalars.items() if a.dtype.kind in "iu"}
        | {k: v for k, v in kwargs.items() if isinstance(v, str)}
        | _fixed_floats(analysis, kwargs, {k: a for k, a in scalars.items() if a.dtype.kind == "f"})
    )
    names = [key for key in kwargs if key not in constants]
    _pin_accelerator(_slot(analysis, "execution"))
    mapped = _mapped_axes(analysis)
    _carriers(analysis, kwargs, mapped)
    frame = _elementwise_dims(kwargs, mapped)
    lane = frame[len(mapped) :]
    fn, src, expr = _expression_fn(analysis, names, tuple(constants.items()), dims={k: _held(kwargs[k], lane) for k in names})
    _refuse_relaid(analysis, kwargs, mapped, lane)
    floats = {sp.Symbol(key): sp.Rational(float(a)) for key, a in scalars.items() if a.dtype.kind == "f" and np.isfinite(a)}
    axes = expression_axes(expr.xreplace(floats), _labelled_axes(kwargs, names, lane))
    if axes is not None:
        axes = tuple((d, _first_coordinate(kwargs, names, d)) for d in mapped) + axes
    dims = frame if axes is None else tuple(a for a, _ in axes)

    over, reduce = _aggregation(analysis)
    if over and over not in dims:
        raise ValueError(
            f"analysis {name!r}: `aggregate.over: {over}` names an axis the "
            f"expression does not produce (it produces {list(dims)})."
        )

    precision, at_precision = _declared_precision(_slot(analysis, "execution"))
    args = []
    for key in names:
        arg_dims, array = _labelled(kwargs[key])
        args.append(_floats_as(_aligned(kwargs[key], arg_dims, frame) if arg_dims else np.asarray(array), precision))
    in_axes = tuple(tuple(0 if d in _labelled(kwargs[key])[0] else None for key in names) for d in mapped)

    with at_precision:
        produced = _map_over(analysis, fn, names, args, in_axes, mapped)

    if reduce is not None:
        produced = reduce(produced, axis=dims.index(over))
        dims = tuple(d for d in dims if d != over)
        axes = None if axes is None else tuple(axis for axis in axes if axis[0] != over)

    declared = tuple(str(d) for d in as_list(_slot(analysis, "dims")))
    if declared and axes is not None and len(dims) == np.ndim(produced) and dims != declared:
        raise ValueError(
            f"analysis {name!r}: declares the axes {list(declared)} where its expression leaves {list(dims)}; `dims` names the axes of a result whose axes its expression does not tell, and never renames or reorders the axes it does."
        )
    if declared:
        dims = declared
    elif np.ndim(produced) == 0:
        dims = ()  # an expression that reduces every axis leaves none to name, and an empty `dims:` cannot be told from an absent one
    if produced.ndim != len(dims):
        raise ValueError(
            f"analysis {name!r}: the expression returned a rank-{produced.ndim} result "
            f"where its declaration implies {len(dims)} axes {list(dims)}. Axis names are "
            "declared, never read off a shape — if the expression reshapes or reduces on "
            f"its own, name the output axes with `dims:`. Lowered expression: {src}"
        )
    if axes is not None and len(axes) != len(dims):
        axes = None
    coords = _coordinates(kwargs, names, dims, axes, expr, mapped)
    return xr.DataArray(produced, dims=list(dims), coords=coords), axes is not None


def _first_coordinate(kwargs, names, d):
    """The coordinate values of axis *d* on the first argument that labels it, or ``None``."""
    return next((kwargs[k].coords[d].values for k in names if d in _labelled(kwargs[k])[0] and d in kwargs[k].coords), None)


def _coordinates(kwargs, names, dims, axes, expr, mapped) -> dict:
    """Each output axis's coordinate: the labels the expression kept along it (:func:`tvbo.codegen.dims.expression_axes`), by position, where they were followed; an axis whose labels are unknown or name no entry has none.

    Where the axes could not be followed at all, the first argument's coordinate of each name is taken whole, unless the expression moves entries along an axis (:data:`tvbo.codegen.dims.MOVING`); then only the mapped axes, which the map keeps whole, are labelled.
    """
    import numpy as np
    import sympy as sp

    from tvbo.codegen.dims import MOVING

    if axes is not None:
        return {d: labels for d, (_, labels) in zip(dims, axes, strict=True) if isinstance(labels, np.ndarray)}
    moving = any(getattr(node.func, "__name__", "") in MOVING for node in sp.preorder_traversal(expr))
    coords = {d: _first_coordinate(kwargs, names, d) for d in dims if not moving or d in mapped}
    return {d: c for d, c in coords.items() if c is not None}


def _render_procedure(analysis, kwargs) -> dict:
    """The outputs of the analysis's ``procedure``, keyed by name, evaluated in order in this process (:func:`_procedure_plan`): an equation step lowered as an ``equation:`` analysis (:func:`render_tvboptim`) over the arguments and earlier steps its expression reads, on the axes its own ``dims`` declare, else the ones its expression leaves, a ``call`` step calling its library function (:func:`tvbo.run.driver.call`), each result a name the later steps read. A procedure beside another invocation, and an argument no step or output reads, are refused before dispatch (:func:`_refuse_beside`, :func:`_refuse_unread`)."""
    from tvbo.run import driver

    name = analysis_name(analysis)
    env, outputs, unlabelled_by_declaration = dict(kwargs), {}, {}
    for kind, key, where, step, reads, call in _procedure_plan(analysis, list(kwargs)):
        _refuse_unlabelled_beside_labelled(where, sorted(reads), env, unlabelled_by_declaration)
        if call is None:
            equation = _slot(step, "equation")
            produced, told = _render_equation(
                _Overlay(analysis, name=f"{name}.{key}", procedure=None, equation=equation, dims=_slot(step, "dims")),
                {n: value for n, value in env.items() if n in reads},
            )
        else:
            produced, told = driver.call(call, env), True
            if kind != "steps":
                produced = _call_output(where, step, driver.output(key, produced))
        produced = with_coordinates(where, produced, declared_coordinates(where, _slot(step, "coords"), env))
        if kind == "steps":
            env[key] = produced
            given = set(() if told else as_list(_slot(step, "dims"))).union(
                *(unlabelled_by_declaration.get(n, ()) for n in reads)
            )
            unlabelled_by_declaration[key] = {
                d for d in getattr(produced, "dims", ()) if d in given and d not in produced.coords
            }
        else:
            outputs[key] = produced
    return outputs


def _refuse_unlabelled_beside_labelled(where: str, reads: list, env: Mapping, unlabelled_by_declaration: Mapping) -> None:
    """Refuse, naming them, an earlier step's result read among *reads* whose axis was given by declaration (*unlabelled_by_declaration*: each step's axes its declared ``dims`` named where its expression did not tell them, or that it kept unlabelled from a step whose axes were so given), beside an operand that labels that axis: its entries were given that axis by declaration, not by the labels of what they were computed from, so they would be paired by position. An axis a step's expression left unlabelled itself (``sort(x, a) - x``) is paired by position as the expression says."""
    for bare in reads:
        for dim in sorted(unlabelled_by_declaration.get(bare, ())):
            labelled = next((n for n in reads if dim in getattr(env[n], "coords", {})), None)
            if labelled is not None:
                raise ValueError(
                    f"{where}: `{bare}` carries no labels along `{dim}`, which `{labelled}` labels, so the two would be paired by position; combine it with operands that leave `{dim}` unlabelled too, or compute it by an expression that keeps the labels."
                )


def _procedure_steps(analysis):
    """``(kind, key, step)`` for each step and then each output of the analysis's ``procedure``, in order."""
    procedure = _slot(analysis, "procedure")
    for kind in ("steps", "output"):
        for key, step in _arg_items(_slot(procedure, kind), kind):
            yield kind, key, step


def _named_like_a_call(analysis, names: list) -> list[tuple[str, str]]:
    """``(what, key)`` for each of *names*, the analysis's arguments and swept axes, and each step and output of its ``procedure``, named like a function an expression of the procedure applies (:func:`tvbo.parse.expression.called_names`), a step's, an output's or one of their coordinates'."""
    from tvbo.parse.expression import called_names

    rhs = [
        _slot(_slot(holder, "equation"), "rhs")
        for _, _, step in _procedure_steps(analysis)
        for holder in (step, *(c for _, c in _arg_items(_slot(step, "coords"), "coords")))
    ]
    called = set().union(*(called_names(str(r)) for r in rhs if r is not None))
    named = [("argument", key) for key in names] + [(f"procedure {k}", key) for k, key, _ in _procedure_steps(analysis)]
    return [(what, key) for what, key in named if key in called]


def _procedure_plan(analysis, names: list) -> list[tuple]:
    """``(kind, key, where, step, reads, call)`` for each step and then each output of the analysis's ``procedure``, in order, *names* being its arguments and swept axes: what the step reads among them and the earlier steps, and the library call a ``call`` step makes (:func:`_step_call`), ``None`` for an equation step.

    Refused, naming it: an argument, step or output named like a function an expression of the procedure calls (:func:`_named_like_a_call`), a step of another type than ``equation`` or ``call``, a ``call`` step without a ``callable`` or with an ``equation``, an equation step with a ``callable`` or ``arguments``, ``dims`` or ``coords`` on a ``call`` step that is no output, a step named like an argument or an earlier step or output, and a step no later step or output reads.
    """
    name = analysis_name(analysis)
    procedure, env, taken, plan, read = _slot(analysis, "procedure"), list(names), set(names), [], set()
    clashing = _named_like_a_call(analysis, names)
    if clashing:
        what, key = clashing[0]
        raise ValueError(
            f"analysis {name!r}, {what} {key!r}: is named like the function `{key}`, which an expression of the procedure calls, so its expressions' names would be ambiguous; rename it."
        )
    for kind, key, step in _procedure_steps(analysis):
        where = f"analysis {name!r}, procedure {kind} {key!r}"
        operation = str(_slot(step, "type") or "equation")
        if operation not in ("equation", "call"):
            raise ValueError(
                f"{where}: is of type `{operation}`; an analysis procedure's steps are equations and library calls (`type: call`)."
            )
        calls = operation == "call"
        wrong = (
            ["`equation`"] * (_slot(step, "equation") is not None)
            if calls
            else [f"`{s}`" for s in ("callable", "arguments") if _slot(step, s)]
        )
        if calls and _slot(step, "callable") is None or wrong:
            raise ValueError(
                f"{where}: is {'a `call` step' if calls else 'an equation step'} and declares {', '.join(wrong) or 'no `callable`'}; a `call` step calls its `callable` with its `arguments`, an `equation` step evaluates its `equation`."
            )
        described = [f"`{s}`" for s in ("dims", "coords") if _slot(step, s)]
        if described and calls and kind != "output":
            raise ValueError(
                f"{where}: declares {' and '.join(described)}, which state what a `call` output returns; a `call` step that is no output is never stored, and the steps after it read its result as the call returns it."
            )
        if key in taken:
            raise ValueError(
                f"{where}: is named like an argument or an earlier step, so its expression's names would be ambiguous."
            )
        call = _step_call(where, step, env) if calls else None
        reads = _step_reads(step, env)
        read |= reads | _coordinate_reads(step, env)
        plan.append((kind, key, where, step, reads, call))
        taken.add(key)
        if kind == "steps":
            env.append(key)
    unread = [key for key, _ in _arg_items(_slot(procedure, "steps"), "steps") if key not in read]
    if unread:
        raise ValueError(
            f"analysis {name!r}: declares the procedure step {', '.join(f'`{k}`' for k in unread)}, which no later step or output reads."
        )
    return plan


def _step_call(where: str, step, names: list) -> dict:
    """The library call a ``call`` step makes, as :func:`tvbo.run.driver.call` reads it: its ``module`` and function ``name``, and each argument as ``{"name": n}`` where it reads the name *n* in scope (``of``) and ``{"value": v}`` where it passes a ``value``.

    Refused, naming the step and the argument: a callable with no ``module``; an argument with a ``used:``, which the analysis's own arguments read; one with both or neither of ``of`` and ``value``, ``value: null`` counting as none, since a ``None`` is not passed; an ``of`` naming nothing in *names*, the analysis's arguments, its swept axes and the earlier steps; and a string ``value`` equal to one of *names*, which reads as a reference that was not written as one.
    """
    call = _slot(step, "callable")
    if not _slot(call, "module"):
        raise ValueError(f"{where}: its `callable` names no `module`; a step calls a function of an installed package.")
    arguments = {}
    for key, arg in _arg_items(_slot(step, "arguments")):
        at, reads, value = f"{where}, argument {key!r}", _slot(arg, "of"), _plain(_slot(arg, "value"))
        if _slot(arg, "used") is not None:
            raise ValueError(
                f"{at}: reads a `used:`; a step's argument reads a name in scope (`of`) or passes a `value`, and data is read by the analysis's own `arguments`."
            )
        if reads is not None and value is not None:
            raise ValueError(f"{at}: declares both of `of` and `value`; it takes one.")
        if reads is None and value is None:
            raise ValueError(
                f"{at}: declares neither `of` nor a `value`; `value: null` is none, a `None` not being passable, so leave the argument out to have the function's own default."
            )
        if reads is not None and str(reads) not in names:
            raise ValueError(
                f"{at}: reads `{reads}`, which names no argument, swept axis or earlier step of the analysis (have {sorted(names)})."
            )
        if isinstance(value, str) and value in names:
            raise ValueError(
                f"{at}: passes the text {value!r}, the name of an argument, swept axis or earlier step; read that one with `of: {value}`, or rename it."
            )
        arguments[key] = {"value": value} if reads is None else {"name": str(reads)}
    return {"module": str(_slot(call, "module")), "function": str(_slot(call, "name")), "arguments": arguments}


def _step_reads(step, env: list) -> set:
    """The names among *env* a procedure step takes as operands: those its equation's expression names, or those its call's arguments read (``of``), a string ``value`` equal to one counted too, so that :func:`_step_call` refuses it by name rather than the argument going unread. What its coordinates read (:func:`_coordinate_reads`) only labels its result."""
    if _slot(step, "callable") is not None:
        named = (
            _slot(a, "of") if _slot(a, "of") is not None else _plain(_slot(a, "value"))
            for _, a in _arg_items(_slot(step, "arguments"))
        )
        return {str(n) for n in named if isinstance(n, str)} & set(env)
    return set(_names_read(_slot(_slot(step, "equation"), "rhs"), tuple(env)))


def _coordinate_reads(holder, names: list) -> set:
    """The entries of *names* the expressions of *holder*'s ``coords`` read."""
    return {
        n
        for _, c in _arg_items(_slot(holder, "coords"), "coords")
        for n in _names_read(_slot(_slot(c, "equation"), "rhs"), tuple(names))
    }


def declared_coordinates(where: str, coords, values: Mapping) -> dict:
    """``{name: (dim, labels, value)}`` for each coordinate *coords* declares, its ``equation`` evaluated once over the entries of *values* it reads, printed for numpy as an analysis's expression is (:func:`_lowered`): an analysis's arguments, a procedure's earlier steps, none for an observation's. *dim* is the axis it lies along, its own name unless it declares one, and *labels* the labels along *dim* of the entries it reads that carry them, by which a coordinate that is no dimension is joined (:func:`with_coordinates`), or ``None``.

    Refused, naming *where* and the coordinate: an expression reading a name *values* does not hold, a value that is not one-dimensional, entries it reads that label *dim* differently, and a coordinate that is no dimension whose expression reads nothing labelled along its axis or whose value holds another number of entries than those labels.
    """
    import numpy as np

    from tvbo.codegen.dims import axis_symbols, labels_agree

    out = {}
    for name, coordinate in _arg_items(coords, "coords"):
        at, rhs = f"{where}, coordinate {name!r}", str(_slot(_slot(coordinate, "equation"), "rhs"))
        dim = str(_slot(coordinate, "dim") or name)
        names = _names_read(rhs, tuple(values))
        dims = tuple((n, _labelled(values[n])[0]) for n in names)
        fn, _, expr = _lowered(rhs, names, "numpy", (), dims)
        unknown = sorted({str(s) for s in expr.free_symbols} - set(names) - axis_symbols(expr, dict(dims)))
        if unknown:
            raise ValueError(f"{at}: reads {unknown}, which name no argument it can read (have {sorted(values)}).")
        value = np.asarray(fn(*(_labelled(values[n])[1] for n in names)))
        if value.ndim != 1:
            raise ValueError(f"{at}: is {value.ndim}-dimensional; a coordinate is one label per entry of its axis.")
        labelled = {n: values[n] for n in names if dim in getattr(values[n], "coords", {})}
        if not labels_agree(labelled.values(), dim):
            raise ValueError(
                f"{at}: reads {sorted(labelled)}, which label `{dim}` differently, so its value would pair their entries by position; lay them out on one set of labels with `join` first."
            )
        first = next(iter(labelled), None)
        labels = None if first is None else np.asarray(labelled[first][dim])
        if dim != name:
            if first is None:
                raise ValueError(
                    f"{at}: lies along `{dim}` and reads nothing labelled along it, so it has no labels to be joined on."
                )
            if len(value) != len(labels):
                raise ValueError(
                    f"{at}: holds {len(value)} values where `{dim}` has the {len(labels)} labels of `{first}`; a coordinate that is no dimension is joined one value per label."
                )
        out[name] = (dim, labels, value)
    return out


def with_coordinates(where: str, value, coords: Mapping):
    """*value*, an array or a dataset, with each coordinate of *coords* (:func:`declared_coordinates`): an axis's labels by position, and a coordinate that is no dimension joined on the labels of its axis. Refused, naming *where* and the coordinate: an axis *value* does not carry, one it labels already, labels of another length than the axis, and a coordinate that is no dimension along an axis *value* does not label or that lacks one of its labels."""
    import xarray as xr

    for name, (dim, labels, values) in coords.items():
        at = f"{where}, coordinate {name!r}"
        if dim not in value.dims:
            raise ValueError(f"{at}: labels an axis no output carries (they carry {sorted(map(str, value.dims))}).")
        if dim != name:
            if dim not in value.coords:
                raise ValueError(f"{at}: lies along `{dim}`, which the output carries without labels to join it on.")
            known = set(labels.tolist())
            missing = [label for label in value[dim].values.tolist() if label not in known]
            if missing:
                raise ValueError(f"{at}: holds no value for the labels {missing[:5]} of `{dim}`.")
            joined = xr.DataArray(values, dims=[dim], coords={dim: labels}).sel({dim: value[dim].values})
            value = value.assign_coords({name: (dim, joined.values)})
            continue
        if name in value.coords:
            raise ValueError(
                f"{at}: labels an axis its inputs already label; a coordinate is declared for an axis without one."
            )
        if len(values) != value.sizes[name]:
            raise ValueError(f"{at}: holds {len(values)} labels where the axis has {value.sizes[name]}.")
        value = value.assign_coords({name: values})
    return value


def _call_output(where: str, step, value):
    """What a ``call`` output returned (:func:`tvbo.run.driver.output`), one array, under the ``dims`` the step declares, whose number must match the array's, a scalar declaring none. Refused, naming the output: a mapping, which an analysis with one ``callable`` stores one array per entry, and an array whose dims contradict those declared, an array of one dim or more declaring none included, dims being never inferred from a shape."""
    import numpy as np
    import xarray as xr

    dims = [str(d) for d in as_list(_slot(step, "dims"))]
    if isinstance(value, dict):
        raise ValueError(
            f"{where}: returns a mapping; a `call` output is one array, and an analysis with one `callable` stores a mapping one array per entry."
        )
    if np.ndim(value) != len(dims):
        raise ValueError(
            f"{where}: returns an array of {np.ndim(value)} dims where it declares the dims {dims}; a `call` output states the dims of what it returns, never inferred from its shape."
        )
    return xr.DataArray(value, dims=dims)


def _reads(analysis, names: list):
    """The entries of *names* the analysis reads: those its invocation reads (:func:`_invocation_reads`) and those its own ``coords`` read (:func:`_coordinate_reads`), or ``None`` where its invocation's reads cannot be told."""
    reads = _invocation_reads(analysis, names)
    return None if reads is None else reads | _coordinate_reads(analysis, names)


def output_sources(analysis, output, targets=None) -> tuple[list, list]:
    """What one *output* of *analysis* is computed by, as the declarations and the references they read: of a ``procedure`` the steps and arguments the output leads back to, and of every other form the whole analysis (:func:`analysis_refs`)."""
    from tvbo.analysis.targets import quantity_readings

    arguments = dict(_arg_items(_slot(analysis, "arguments")))
    steps = [(kind, key, step) for kind, key, step in _procedure_steps(analysis)]
    if not any(kind == "output" and key == output for kind, key, _ in steps):
        return [analysis], analysis_refs(analysis, targets)
    names, needed, parts = [*arguments, *(key for _, key, _ in steps)], set(), []
    for kind, key, step in reversed(steps):
        if key == output if kind == "output" else key in needed:
            needed |= _step_reads(step, names) | _coordinate_reads(step, names)
            parts.append(step)
    read = {name: argument for name, argument in arguments.items() if name in needed}
    refs = [ref for argument in read.values() for ref in argument_refs(argument)]
    return [*parts, read], _dref.with_label_references(quantity_readings(refs, targets))


def _invoked(form):
    """What an invocation form calls: a ``function`` by its name, a ``callable`` or ``class_call`` by its module and name."""
    return form if isinstance(form, str) else (_slot(form, "module"), _slot(form, "name"))


def _own_curated_entry(analysis) -> dict | None:
    """The curated function the analysis's ``iri`` names, where the analysis makes that function's own call, ``None`` where it does not: its ``iri`` names no curated function, or the analysis states a ``callable``, ``class_call`` or ``function`` of its own, which takes its own arguments."""
    from tvbo.data.registry import curated_key
    from tvbo.datamodel.dialect import INVOCATION_FORMS, curated_entry

    iri = _slot(analysis, "iri")
    key = curated_key(str(iri), "Function") if iri is not None else None
    entry = curated_entry("Function", key) if key is not None else None
    own = entry is not None and all(_invoked(_slot(analysis, f)) == _invoked(entry.get(f)) for f in INVOCATION_FORMS)
    return entry if own else None


def _curated_arguments(analysis) -> set[str] | None:
    """The arguments the curated function whose own call the analysis makes declares (:func:`_own_curated_entry`), ``None`` where it makes none or the function declares none."""
    arguments = (_own_curated_entry(analysis) or {}).get("arguments")
    return {name for name, _ in _arg_items(arguments)} if arguments else None


def _invocation_reads(analysis, names: list):
    """The entries of *names* the analysis's ``equation``, any step or output of its ``procedure`` (its ``coords`` included), a placeholder of its ``callable.command``, the curated function its ``iri`` names (:func:`_curated_arguments`) or a ``callable`` or ``class_call`` of its own (:func:`_callable_parameters`) read, every entry where that callable takes any keyword (``**kwargs``), or ``None`` for an invocation whose reads cannot be told (a callable whose signature cannot be read or that runs in an interpreter ``environment``, a procedure with an equation step that has no expression, a call step reading a name not in scope, or an argument, step or output named like a function its expressions call, which :func:`_procedure_plan` refuses by name)."""
    command = _slot(_slot(analysis, "callable"), "command")
    if command is not None:
        from tvbo.run.command import placeholders

        return placeholders(command) & set(names)
    if _slot(analysis, "procedure") is not None:
        if _named_like_a_call(analysis, names):
            return None
        env, read = list(names), set()
        for _, key, step in _procedure_steps(analysis):
            calls = str(_slot(step, "type") or "equation") == "call"
            if not calls and _slot(_slot(step, "equation"), "rhs") is None:
                return None
            if calls and any(
                str(_slot(a, "of")) not in env for _, a in _arg_items(_slot(step, "arguments")) if _slot(a, "of") is not None
            ):
                return None
            read |= _step_reads(step, env) | _coordinate_reads(step, env)
            env.append(key)
        return read & set(names)
    rhs = _slot(_slot(analysis, "equation"), "rhs")
    if rhs is not None:
        return set(_names_read(rhs, tuple(names)))
    declared = _curated_arguments(analysis)
    if declared is not None:
        return declared & set(names)
    parameters = _callable_parameters(analysis)
    if parameters is None:
        return None
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        return set(names)
    return {p.name for p in parameters if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)} & set(names)


def _invoked_callable(analysis) -> tuple | None:
    """``(invoked, is_class)``: the ``callable`` or ``class_call`` *analysis* declares, as imported, and whether it is the class; ``None`` where it declares neither."""
    call = _slot(analysis, "callable")
    form = call if call is not None else _slot(analysis, "class_call")
    if form is None:
        return None
    return _import_attr(str(_slot(form, "module", "")), str(_slot(form, "name", "")), analysis_name(analysis)), call is None


def _callable_parameters(analysis) -> list | None:
    """The parameters of the ``callable`` *analysis* declares, or of the ``__call__`` of its ``class_call`` as an instance is called, without the ``self`` a plain method takes and a ``staticmethod`` or ``classmethod`` does not, each as its own signature states them, a ``functools.wraps`` wrapper's and not the function it wraps (:func:`_invoked_callable`); ``None`` where it declares neither, its ``callable`` runs a ``command``, it runs in an interpreter ``environment`` (:func:`interpreter_environment`), which imports it there, or its signature cannot be read."""
    if _slot(_slot(analysis, "callable"), "command") is not None or interpreter_environment(analysis) is not None:
        return None
    declared = _invoked_callable(analysis)
    if declared is None:
        return None
    invoked, is_class = declared
    takes_self = is_class and not isinstance(inspect.getattr_static(invoked, "__call__", None), (staticmethod, classmethod))
    try:
        parameters = list(
            inspect.signature(invoked.__call__ if is_class else invoked, follow_wrapped=False).parameters.values()
        )
    except (TypeError, ValueError):
        return None
    return parameters[1:] if takes_self else parameters


def _taken_by_position(views: list, unread: list) -> str:
    """The sentence naming why a callable of *views* (:func:`_callable_parameters`) may not be handed the entries of *unread*, an analysis handing every argument by keyword: that it takes them by position only (``/``), or, where it takes positional arguments (``*args``), that they cannot reach those if meant for them, said as a condition since a misspelt name is not; empty where neither holds."""
    for view in views:
        parameters = _callable_parameters(view) or []
        by_position = [p.name for p in parameters if p.kind is p.POSITIONAL_ONLY and p.name in unread]
        if by_position:
            return f" Its callable takes {', '.join(f'`{k}`' for k in by_position)} by position only (`/`), and an analysis hands every argument by keyword: make {'it a keyword parameter' if len(by_position) == 1 else 'them keyword parameters'}."
        starred = next((p.name for p in parameters if p.kind is p.VAR_POSITIONAL), None)
        if starred is not None:
            return f" If {', '.join(f'`{k}`' for k in unread)} {'is' if len(unread) == 1 else 'are'} meant for its positional arguments (`*{starred}`): an analysis hands every argument by keyword, so name each as a parameter."
    return ""


def _refuse_unread(analysis, views: list, names: list) -> None:
    """Refuse an argument of *names* that none of *views*, the analysis or the function each cell of its ``iri`` sweep invokes, reads (:func:`_reads`), so a misspelt name cannot pass unnoticed; one view whose reads cannot be told accepts every name."""
    reads = [_reads(view, names) for view in views]
    if any(r is None for r in reads):
        return
    unread = sorted(set(names).difference(*reads))
    if unread:
        raise ValueError(
            f"analysis {analysis_name(analysis)!r}: reads no argument named {', '.join(f'`{k}`' for k in unread)}; every declared argument and swept axis is read by its equation, by a step or output of its procedure, by a placeholder of its command, by the curated function its `iri` names, which declares the arguments it takes, by a keyword parameter of its own `callable` or `class_call`, by one of the functions its `iri` sweep invokes, or by one of its `coords`.{_taken_by_position(views, unread)}"
        )


@functools.lru_cache(maxsize=1024)
def _names_read(rhs, names: tuple) -> tuple:
    """The entries of *names* the expression *rhs* reads, in the order of *names*, *rhs* parsed over them as an equation is parsed to be lowered (:func:`_parse`), once per expression and names."""
    free = {str(symbol) for symbol in _parse(str(rhs), names).free_symbols}
    return tuple(n for n in names if n in free)


def render_command(analysis, kwargs):
    """Renderer that runs the analysis's ``callable.command`` as a process (:func:`tvbo.run.command.render_command`), imported on call because that module imports this one's helpers."""
    from tvbo.run.command import render_command as run

    return run(analysis, kwargs)


def render_environment(analysis, kwargs):
    """Renderer that makes the analysis's library calls in its ``environment``, located (:func:`environment_location`) as :func:`run_analysis` states it, through tvbo's driver (:func:`tvbo.run.environment.run_in_environment`): the ``call`` steps of its ``procedure`` in order, each output stored under its key, or its one ``callable`` with every argument, stored as an in-process callable's return is. Under ``execution.timing`` the driver evaluates the calls ``warmup + repeats`` times in one process and the record has one part per call, timed from its start until what it returned is ready, the peak of the driver's process as ``peak_memory`` and that peak once its imports and inputs were in as ``baseline_memory``.

    Refused, naming the analysis: an equation step, which the driver does not lower, and an analysis with neither a procedure nor a library ``callable``.
    """
    from tvbo.run.environment import run_in_environment
    from tvbo.run.timing import RunTiming, all_finite

    name, where = analysis_name(analysis), f"analysis {analysis_name(analysis)!r}"
    call = _slot(analysis, "callable")
    if _slot(analysis, "procedure") is not None:
        plan = _procedure_plan(analysis, list(kwargs))
        equations = [key for _, key, _, _, _, step_call in plan if step_call is None]
        if equations:
            raise ValueError(
                f"{where}: runs in an `environment` and declares the equation step {', '.join(f'`{k}`' for k in equations)}; there every step is a library call, and an equation over what they return is a further analysis."
            )
        steps = [{"name": key, **step_call} for _, key, _, _, _, step_call in plan]
        outputs = {key: (at, step) for kind, key, at, step, _, _ in plan if kind == "output"}
    elif call is not None and _slot(call, "module") and _slot(call, "command") is None:
        arguments = {key: {"name": key} for key in kwargs}
        steps = [
            {"name": name, "module": str(_slot(call, "module")), "function": str(_slot(call, "name")), "arguments": arguments}
        ]
        outputs = {}
    else:
        raise ValueError(
            f"{where}: runs in an `environment`, which makes library calls: a `procedure` of `call` steps or one `callable` with its `module`."
        )
    timing = RunTiming.declared(analysis)
    evaluations = 1 if timing is None else timing.warmup + timing.repeats
    environment = _slot(analysis, "environment")
    returned, timed, peak = run_in_environment(where, environment, steps, list(outputs) or [name], kwargs, evaluations)
    if outputs:
        produced = {key: _call_output(at, step, returned[key]) for key, (at, step) in outputs.items()}
    else:
        produced = returned[name] if isinstance(returned[name], dict) else {name: returned[name]}
    if timing is None:
        return produced
    finite = all_finite(produced)
    for part, seconds in timed["seconds"].items():
        timing.add(part, seconds, finite)
    record = timing.record(peak, timed["baseline_memory"])
    return produced | {f"timing__{key}": value for key, value in record.items()}


RENDERERS = {
    "inprocess": render_inprocess,
    "tvboptim": render_tvboptim,
    "command": render_command,
    "environment": render_environment,
}
"""Backend name -> renderer ``fn(analysis, kwargs) -> produced``.

``Analysis.execution.backend`` selects one, exactly as it selects an experiment's engine. A backend that renders experiments does not automatically render analyses: this registry is what makes the difference explicit, so an unrendered backend raises instead of being silently run by another.
"""

TIMED_RENDERERS = frozenset({"command", "environment"})
"""The backends of :data:`RENDERERS` that time what they run under ``execution.timing``; every other refuses the declaration."""

_DEFAULT_RENDERER = "inprocess"


def _render(analysis, kwargs):
    """Dispatch the declared invocation to the renderer its ``execution.backend`` names (:func:`_renderer`), once what no renderer is handed is refused (:func:`_refuse_before_dispatch`), handing it its operands (:func:`_operands`)."""
    _refuse_before_dispatch(analysis, list(kwargs))
    return _renderer(analysis)(analysis, _operands(analysis, kwargs))


def _refuse_before_dispatch(analysis, names: list) -> None:
    """Refuse, in this order, an ``execution.timing`` on a backend that does not time what it runs (:data:`TIMED_RENDERERS`), a clash of forms (:func:`_refuse_beside`) and an argument of *names* that nothing reads (:func:`_refuse_unread`): what :func:`_render` refuses before it dispatches a call, and ``tvbo validate study`` before it prepares one (:func:`_calls`)."""
    if _slot(_slot(analysis, "execution"), "timing") is not None and _backend(analysis) not in TIMED_RENDERERS:
        raise NotImplementedError(
            f"analysis {analysis_name(analysis)!r} declares `execution.timing`, and only an analysis that runs a command (`execution.backend: command`) or in an `environment` times what it runs: any other timing record is a run's, declared under an experiment's `execution`."
        )
    _refuse_beside(analysis)
    _refuse_unread(analysis, [analysis], names)


def _operands(analysis, kwargs: dict) -> dict:
    """The entries of *kwargs* the invocation of *analysis* reads (:func:`_invocation_reads`), a curated function's and a ``callable`` or ``class_call`` of its own alike: one only the analysis's own ``coords`` read labels the result (:func:`declared_coordinates`) and is no operand."""
    reads = _invocation_reads(analysis, list(kwargs)) if _slot(analysis, "coords") else None
    return kwargs if reads is None else {k: v for k, v in kwargs.items() if k in reads}


def _calls(analysis, kwargs: dict) -> Iterable[dict]:
    """The arguments of each call the renderer of *analysis* would make on *kwargs* (:func:`_render`), none made, once what :func:`_render` refuses before it dispatches is refused (:func:`_refuse_before_dispatch`, :func:`_renderer`): its operands (:func:`_operands`) at each cell of the axes it maps over, cut as the cell is reached (:func:`_entries`), as in process and where the ``tvboptim`` renderer evaluates an equation one cell at a time (:func:`_per_cell`), there once an ``aggregate`` over cells of different machine classes is refused (:func:`_refuse_machines_aggregated`); and whole, for the one vectorised call of an equation or procedure that renderer lowers on arguments that carry no padding, once its mapped axes are checked as that call checks them (:func:`_carriers`). The renderer's own refusals of the form it is handed, and what lowering an equation or a procedure refuses, are not made."""
    _refuse_before_dispatch(analysis, list(kwargs))
    tvboptim = _renderer(analysis) is render_tvboptim
    operands, mapped = _operands(analysis, kwargs), _mapped_axes(analysis)
    if tvboptim:
        if not _padded_arguments(operands):
            _carriers(analysis, operands, mapped)
            return [operands]
        _refuse_machines_aggregated(analysis, operands)
    return _entries(analysis, operands, mapped)[0]


_TAKES_NONE = {
    "table": ("arguments", "explorations", "dims", "coords", "aggregate", "apply_on_dimension", "execution", "environment"),
    "procedure": ("dims", "coords", "aggregate", "apply_on_dimension"),
    "callable.command": ("aggregate", "apply_on_dimension"),
    "environment": ("aggregate", "apply_on_dimension"),
}
"""The slots a form of :data:`tvbo.datamodel.dialect.ANALYSIS_FORMS` takes none of, a form inside one spelled as its slot path: a table is converted as its mapping declares it, by no renderer, a procedure's outputs are each lowered on their own, under their own ``dims`` and ``coords``, and a command's process reads each argument whole and writes its outputs as they are, so nothing maps it over an axis or reduces what it wrote; an analysis run in an interpreter ``environment`` (:func:`interpreter_environment`), which is no form but a slot beside one, hands its calls their arguments whole in another process, so nothing maps or reduces there either. A table's ``environment`` is likewise one that names an interpreter; one that lists packages only is no clash."""


def _declares(analysis, slot: str):
    """What the analysis declares under *slot*, an ``environment`` counting only where it names an interpreter (:func:`interpreter_environment`)."""
    return interpreter_environment(analysis) if slot == "environment" else _slot(analysis, slot)


def _refuse_beside(analysis) -> None:
    """Refuse an analysis declaring two of :data:`tvbo.datamodel.dialect.ANALYSIS_FORMS`, or one, or an interpreter ``environment``, beside a slot it takes none of (:data:`_TAKES_NONE`), before any renderer or importer could run one and drop the other."""
    from tvbo.datamodel.dialect import ANALYSIS_FORMS

    declared = [k for k in ANALYSIS_FORMS if _slot(analysis, k) is not None]
    forms = ", ".join(f"`{k}`" for k in ANALYSIS_FORMS)
    if declared:
        form = next(
            (path for path in _TAKES_NONE if path.startswith(f"{declared[0]}.") and _at(analysis, path) is not None),
            declared[0],
        )
        clashing = declared[1:] + [k for k in _TAKES_NONE.get(form, ()) if _declares(analysis, k)]
        if clashing:
            raise ValueError(
                f"analysis {analysis_name(analysis)!r}: declares `{form}:` beside {', '.join(f'`{k}`' for k in clashing)}. An analysis computes its container one way, one of {forms}"
                + (
                    f", and a `{form}` takes no {', '.join(f'`{k}`' for k in _TAKES_NONE[form])}."
                    if form in _TAKES_NONE
                    else "."
                )
            )
    if interpreter_environment(analysis) is not None:
        clashing = [k for k in _TAKES_NONE["environment"] if _slot(analysis, k)]
        if clashing:
            raise ValueError(
                f"analysis {analysis_name(analysis)!r}: runs in its `environment` and declares {', '.join(f'`{k}`' for k in clashing)}; its calls take their arguments whole in another process, so it takes no {', '.join(f'`{k}`' for k in _TAKES_NONE['environment'])}."
            )


def _at(obj, path: str):
    """The slot a dotted *path* names below *obj*, read with :func:`_slot` at each step."""
    for slot in path.split("."):
        obj = _slot(obj, slot)
    return obj


def _backend(analysis) -> str:
    """The key of :data:`RENDERERS` the analysis's ``execution.backend`` names, lower-cased, ``environment`` for an analysis whose ``environment`` names an interpreter (:func:`interpreter_environment`), else the default renderer's; an ``execution.backend`` beside such an ``environment`` is refused, its interpreter being what runs the calls."""
    backend = _slot(_slot(analysis, "execution"), "backend")
    if interpreter_environment(analysis) is not None:
        if backend:
            raise ValueError(
                f"analysis {analysis_name(analysis)!r}: declares `execution.backend: {backend}` beside an `environment`, whose interpreter makes its calls; it declares no backend."
            )
        return "environment"
    return str(backend).lower() if backend else _DEFAULT_RENDERER


def _renderer(analysis):
    """The renderer the analysis's ``execution.backend`` names (:data:`RENDERERS`)."""
    backend = _slot(_slot(analysis, "execution"), "backend")
    renderer = RENDERERS.get(_backend(analysis))
    if renderer is None:
        raise NotImplementedError(
            f"analysis {analysis_name(analysis)!r} declares `execution.backend: {backend}`, which "
            f"has no analysis renderer (have {sorted(RENDERERS)}). An analysis is not run "
            "by a different backend than the one it asks for — either register a renderer "
            "for it or declare one that exists."
        )
    return renderer


def argument_value(arg, where: str, cells=(), skipped=(), **refs):
    """One declared argument's value: its literal ``value`` as written, the labelled array its ``used:`` reference names (:func:`tvbo.data.dataref.resolve_dataref`, given *refs*), or the arrays its ``stack`` names stacked into one (:func:`_stacked`).

    The one reading of an argument that an analysis and a parameter producer share, *where* naming the argument when it declares more than one of the three or its container cannot be found. *cells* are the axes an analysis maps over (``apply_on_dimension``), along which a ``used:`` read keeps the marks of a container whose cells were padded onto one grid, for each cell to be trimmed as it is taken (:func:`_per_entry`); *skipped* are the axes its function skips that padding along itself (:func:`_skipped_axes`), along which a ``used:`` read and each entry of a ``stack`` hand the padding over as NaN without its marks (:func:`tvbo.data.dataref.trim_to_cell`). A ``stack`` reads its entries whole along *cells*, refused where they reach the padding there, since the array it builds keeps no marks for each cell to be trimmed by.
    """
    used = _slot(arg, "used")
    value = _slot(arg, "value")
    stack = _slot(arg, "stack")
    if used is not None and value is not None:
        raise ValueError(
            f"{where}: `value` and `used` are mutually exclusive — an argument is either a literal or a sourced array."
        )
    if stack is not None and (used is not None or value is not None):
        raise ValueError(
            f"{where}: `stack` and `{'used' if used is not None else 'value'}` are mutually exclusive — a stacked argument takes its arrays from its entries."
        )
    if stack is not None:
        return _stacked(stack, where, skipped, **refs)
    return value if used is None else _resolved(used, where, cells=cells, skipped=skipped, **refs)


def _resolved(used, where: str, **refs):
    """The labelled array the DataRef *used* names (:func:`tvbo.data.dataref.resolve_dataref`, given *refs*), a missing or ambiguous container refused naming *where*."""
    try:
        return _dref.resolve_dataref(used, **refs)
    except (FileNotFoundError, _dref.AmbiguousContainerError) as e:
        raise type(e)(f"{where}: {e}") from e


def _stacked(stack, where: str, skipped: list, **refs):
    """The arrays a ``stack`` names, read as arguments are (:func:`argument_value`), the padding of cells along *skipped* left as NaN, and stacked into one labelled array along its declared ``dims``, under the rules ``ArgumentStack`` states."""
    import math

    import numpy as np
    import xarray as xr

    dims = [str(d) for d in as_list(_slot(stack, "dims"))]
    keys, arrays = [], []
    for position, item in enumerate(as_list(_slot(stack, "entries"))):
        labels = {str(k): _plain(_slot(v, "value")) for k, v in keyed_items(_slot(item, "labels"), "labels")}
        at = f"{where}, stack entry {labels or position}"
        if set(labels) != set(dims):
            raise ValueError(
                f"{at}: labels {sorted(labels)} where the stack declares dims {dims}; an entry names one label per stacked dimension and no other."
            )
        array = argument_value(item, at, skipped=skipped, **refs)
        if not isinstance(array, xr.DataArray):
            if np.ndim(array):
                raise ValueError(f"{at}: reads an array with no named dimensions, so it cannot be stacked by name.")
            array = xr.DataArray(array)
        if set(array.dims) & set(dims):
            raise ValueError(
                f"{at}: carries the stacked dimension {sorted(set(array.dims) & set(dims))} itself; select it away with `sel`, or stack along another name."
            )
        keys.append(tuple(labels[d] for d in dims))
        arrays.append(array)
    machines = {key: machine_of(array) for key, array in zip(keys, arrays, strict=True)}
    repeated = sorted({k for k in keys if keys.count(k) > 1}, key=str)
    if repeated:
        raise ValueError(
            f"{where}: stack entries repeat the labels {repeated} on {dims}; each entry is one value of the stack."
        )
    own = {tuple(a.dims) for a in arrays}
    if len({frozenset(d) for d in own}) > 1:
        raise ValueError(
            f"{where}: stack entries carry different dimensions {sorted(own)}; entries are stacked along their shared dimensions only."
        )
    order = next(iter(own)) if len(own) == 1 else tuple(sorted(arrays[0].dims))
    arrays = _padded([a.transpose(*order) for a in arrays], dims, keys, where)
    bare = [d for d in order if not any(d in a.coords for a in arrays)]
    try:
        coords = {d: sorted({k[i] for k in keys}) for i, d in enumerate(dims)}
    except TypeError as e:
        raise ValueError(f"{where}: the labels of one stacked dimension mix numbers and strings ({e}).") from e
    gaps = len(keys) < math.prod(len(c) for c in coords.values()) or any(
        not a.indexes[d].equals(arrays[0].indexes[d]) for a in arrays for d in order if d not in bare
    )
    if gaps:  # a gap is NaN, so a stack with one holds floats
        arrays = [a.astype(float) if a.dtype.kind in "biu" else a for a in arrays]
    arrays = xr.align(*arrays, join="outer")
    dtype = np.result_type(*(a.dtype for a in arrays))
    out = xr.DataArray(
        np.full([len(coords[d]) for d in dims] + list(arrays[0].shape), np.nan if dtype.kind in "fc" else 0, dtype=dtype),
        dims=dims + list(order),
        coords={**coords, **{d: arrays[0][d].values for d in order if d in arrays[0].coords}},
    )
    for key, array in zip(keys, arrays, strict=True):
        out.loc[dict(zip(dims, key, strict=True))] = array.values
    return _labelled_by_machine(out, dims, coords, machines)


def _labelled_by_machine(out, dims: list, coords: dict, machines: dict):
    """The stacked array *out* with the machines its entries were timed on (*machines*, by entry key, :func:`machine_of`): one shared by every entry that names one as attributes, and several, which the stack compares along its declared *dims*, as one coordinate per field of :data:`MACHINE` on those dims, empty where an entry names none."""
    import numpy as np

    found = set(machines.values()) - {None}
    if len(found) == 1:
        return out.assign_attrs(machine_attrs(next(iter(found))))
    if not found:
        return out
    labels = {field: np.full([len(coords[d]) for d in dims], "", dtype=object) for field in MACHINE}
    for key, machine in machines.items():
        at = tuple(coords[d].index(label) for d, label in zip(dims, key, strict=True))
        for field, value in zip(MACHINE, machine or ("",) * len(MACHINE), strict=True):
            labels[field][at] = value
    return out.assign_coords({field: (dims, values.astype(str)) for field, values in labels.items()})


def _joined(analysis, kwargs: dict) -> dict:
    """*kwargs* with every argument that declares a ``join`` laid out on the labels of the argument it names, under the rules ``ArgumentJoin`` states."""
    import numpy as np
    import xarray as xr

    out = dict(kwargs)
    arguments = dict(_arg_items(_slot(analysis, "arguments")))
    for key, arg in arguments.items():
        join = _slot(arg, "join")
        if join is None:
            continue
        dim, to, tolerance = str(_slot(join, "dim")), str(_slot(join, "to")), _slot(join, "tolerance")
        where = f"analysis {analysis_name(analysis)!r}, argument {key!r}"
        if to == key or to not in kwargs:
            raise ValueError(
                f"{where}: `join.to: {to}` names no other argument of this analysis (have {sorted(k for k in kwargs if k != key)})."
            )
        if _slot(arguments.get(to), "join") is not None:
            raise ValueError(
                f"{where}: joins {to!r}, which is joined to another argument itself; join both to the same argument."
            )
        for name, value in ((key, kwargs[key]), (to, kwargs[to])):
            if not isinstance(value, xr.DataArray) or dim not in value.coords or dim not in value.dims:
                raise ValueError(
                    f"{where}: `join` matches labels along {dim!r}, and argument {name!r} carries no {dim!r} axis with a coordinate."
                )
            if len(set(value[dim].values.tolist())) != value.sizes[dim]:
                raise ValueError(
                    f"{where}: argument {name!r} repeats a label along {dim!r}, so a label names no single entry."
                )
        mine, theirs = kwargs[key][dim].values, kwargs[to][dim].values
        if tolerance is None:
            unmatched = sorted(set(mine.tolist()) ^ set(theirs.tolist()), key=str)
            if unmatched:
                raise ValueError(
                    f"{where}: the labels {unmatched[:5]} along {dim!r} are carried by one of {key!r} and {to!r} only; `join` without `tolerance` matches labels as written."
                )
            out[key] = kwargs[key].sel({dim: theirs})
            continue
        distance = np.abs(theirs.astype(float)[:, None] - mine.astype(float)[None, :])
        nearest = distance.argmin(axis=1)
        far = theirs[distance[np.arange(len(theirs)), nearest] > float(tolerance)]
        if len(mine) != len(theirs) or len(set(nearest.tolist())) != len(nearest) or len(far):
            raise ValueError(
                f"{where}: along {dim!r} the {len(mine)} labels of {key!r} do not match the {len(theirs)} of {to!r} one to one within {tolerance}"
                + (f" (no label within it of {far[:5].tolist()})" if len(far) else "")
                + "."
            )
        out[key] = kwargs[key].isel({dim: nearest}).assign_coords({dim: theirs})
    return out


def reference_context(results_root=None, datasets=None, source_dir=None, targets=None) -> dict:
    """What an analysis reads its references against (:func:`tvbo.data.dataref.resolve_dataref`): the results under *results_root*, the study's *datasets*, where a ``cohort`` reference finds its members, its folder *source_dir*, which a relative ``bids_root`` resolves against, and its *targets*, whose quantities a ``quantity`` reference reads; each reference is read in its source's node order, since the analysis lays its arguments out on one itself (:func:`_on_one_node_order`)."""
    return {
        "results_root": results_root,
        "datasets": datasets,
        "source_dir": source_dir,
        "targets": targets,
        "reconcile": False,
    }


def _read_in_turn(readers: Mapping) -> dict:
    """``{name: value}``: each argument of *readers*, ``{name: reader}``, read by its reader in declaration order, the first read that fails raising."""
    return {key: value_of() for key, value_of in readers.items()}


def _kwargs_of(analysis, refs: Mapping, read=_read_in_turn) -> tuple[dict, dict]:
    """``(kwargs, node_coords)``: the analysis's arguments as kwargs — literals as written, ``used:`` refs resolved against *refs* (:func:`argument_value`, :func:`reference_context`) — and the node order those that name the same nodes were laid out on (:func:`_on_one_node_order`).

    Its arguments are read by *read*, handed ``{name: reader}``, each reader taking nothing and giving its argument, and giving ``{name: value}``: in turn by the run (:func:`_read_in_turn`), and by ``tvbo validate study`` every one it can, each failure kept, before any check across them (:func:`prepare_calls`). A sourced argument arrives as a labelled ``xarray.DataArray`` (sliced by :func:`tvbo.data.dataref.resolve_dataref`), never a bare positional array, so the callable selects by name, the marks of a container whose cells were padded onto one grid kept along the axes the analysis maps over for each cell to be trimmed as it is taken (:func:`argument_value`), and one that declares a ``join`` on the labels of the argument it names (:func:`_joined`). Along the axes the analysis's function skips that padding along itself (:func:`_skipped_axes`) the marks are taken off and the padding left as NaN; an axis among those that no argument carries as an axis or a coordinate is refused, by the read where it reaches the padding along another axis (:func:`tvbo.data.dataref.trim_to_cell`), since which axes an argument carries is known only once it is read, and else once every argument is read. It arrives in its source's node order, whatever its ``reconcile``, which :func:`_on_one_node_order` lays out with the analysis's other arguments. An argument a command takes as a path arrives as that path, read by its own reader (:func:`_command_path`). Timing records of different machine classes are refused across arguments (:func:`_arguments_on_one_machine`), and those the analysis maps over across the arguments of each cell (:func:`_per_entry`); a ``stack`` labels its entries with theirs.
    """
    name, mapped, skipped = analysis_name(analysis), _mapped_axes(analysis), _skipped_axes(analysis)
    readers = {}
    for key, arg in _arg_items(_slot(analysis, "arguments")):
        where = f"analysis {name!r}, argument {key!r}"
        readers[key] = (
            functools.partial(_command_path, arg, where, refs["source_dir"])
            if _taken_as_path(analysis, arg)
            else functools.partial(argument_value, arg, where, mapped, skipped, **refs)
        )
    kwargs = read(readers)
    unknown, carried = _dref.uncarried(skipped, *kwargs.values())
    if unknown:
        raise ValueError(
            f"analysis {name!r}: `skips_padding_along` names {', '.join(map(repr, unknown))}, neither an axis or coordinate an argument carries (they carry {carried}) nor an argument whose `value` writes one."
        )
    _arguments_on_one_machine(analysis, kwargs)
    return _on_one_node_order(analysis, _joined(analysis, kwargs), refs)


def _arguments_on_one_machine(analysis, kwargs: Mapping, cell: str = "") -> None:
    """Refuse timing records of different machine classes among *kwargs*, the arguments of *analysis*, at the *cell* of its mapped axes where one is named (:func:`one_machine`)."""
    one_machine(
        f"analysis {analysis_name(analysis)!r}{cell}",
        {f"argument {key!r}": value for key, value in kwargs.items()},
        "time what is compared on one machine, or compare machines by stacking the records along a declared axis (`stack`), which labels each with its machine.",
    )


MACHINE = ("cpu_model", "gpu_model")
"""The attributes of a timing record that name the class of machine it was timed on (:func:`tvbo.run.timing.machine`), which timings are comparable within; its ``host`` is kept beside them and never compared, since nodes of one class and a laptop whose host name changed are one machine to compare on."""


def machine_of(value) -> tuple | None:
    """The machine class a timing record names (:data:`MACHINE`), ``None`` for a value that names none, which is no timing record."""
    attrs = getattr(value, "attrs", None) or {}
    return machine_class(attrs) if "cpu_model" in attrs else None


def machine_class(machine: Mapping) -> tuple:
    """The machine class (:data:`MACHINE`) that *machine*, the attributes of a timing record or a machine's fields (:func:`tvbo.run.timing.machine`), names."""
    return tuple(str(machine.get(field, "")) for field in MACHINE)


def machine_attrs(machine: tuple) -> dict:
    """The attributes a timing record of the class *machine* (:func:`machine_class`) carries, the fields it names."""
    return {field: value for field, value in zip(MACHINE, machine, strict=True) if value}


def one_machine(where: str, values: Mapping, remedy: str) -> None:
    """Refuse, naming the first two and *remedy*, values of *values* that are timing records of different machine classes (:func:`machine_of`), which may not be set side by side unlabelled; a value that names no machine passes."""
    one_class(where, {label: machine_of(value) for label, value in values.items()}, remedy)


def one_class(where: str, classes: Mapping, remedy: str) -> None:
    """Refuse, naming the first two and *remedy*, different machine classes among *classes*, the class each timing record names (:func:`machine_class`) keyed by what names the record, ``None`` for a value that is no timing record."""
    machines = {}
    for label, machine in classes.items():
        if machine is not None:
            machines.setdefault(machine, label)
    if len(machines) > 1:
        (first, a), (second, b) = list(machines.items())[:2]
        raise ValueError(
            f"{where}: sets side by side timing records of different machines, {a} from {' / '.join(filter(None, first))} and {b} from {' / '.join(filter(None, second))}; {remedy}"
        )


def _on_one_node_order(analysis, kwargs: dict, refs: dict) -> tuple[dict, dict]:
    """*kwargs*, the analysis's arguments (:func:`_kwargs_of`, given the same *refs*), with those that name the same nodes differently or in different orders laid out on one set of names in one order (:func:`tvbo.data.dataref.reconcile_by_label`), and that order keyed by the name of each node axis that moved, an empty mapping where none did.

    A labelled argument takes part unless a reference it reads declares ``reconcile: none``. Its node axes are :func:`tvbo.data.dataref.node_axes`, and names are matched through the region aliases of the networks the arguments are read from (:func:`_shared_names`). The order is the names sorted, so it never depends on the order the arguments are declared in, nothing moves where the axes already agree, and an axis that agrees in order alone is only renamed. An argument that declares ``by_label`` is refused where it cannot be matched, naming the analysis and the argument: one with no labelled axis; one with an axis that carries no coordinate (a node axis beside a labelled ``band``, the unlabelled half of a matrix), which can only be paired by position; one that lacks a name another ``by_label`` argument carries; and one whose nodes no other argument names. Any argument is refused that would be paired by position with those that moved (:func:`_refuse_left_behind`).
    """
    import xarray as xr

    where = f"analysis {analysis_name(analysis)!r}"
    modes = {
        key: {_dref.reconcile_mode(ref) for ref in argument_refs(arg)} for key, arg in _arg_items(_slot(analysis, "arguments"))
    }
    stored = {key for key, stated in modes.items() if "none" in stated}
    insisting = [key for key, stated in modes.items() if "by_label" in stated and key not in stored]
    names = {
        key: {d: tuple(map(str, value.coords[d].values)) for d in _dref.node_axes(value)}
        for key, value in kwargs.items()
        if isinstance(value, xr.DataArray) and key not in stored
    }
    for key in insisting:
        _refuse_unlabelled(kwargs[key], f"{where}, argument {key!r}")
    out, node_order, matched = dict(kwargs), {}, set()
    aliases = _shared_names(analysis, names, refs)
    groups = _named_nodes(
        {key: {d: tuple(aliases.get(n, n) for n in held) for d, held in axes.items()} for key, axes in names.items()},
        insisting,
    )
    for nodes, axes in groups.items():
        if len(axes) == 1:
            continue
        matched |= axes.keys()
        stated = {names[key][d] for key, dims in axes.items() for d in dims}
        if len(stated) == 1:
            continue
        orders = {tuple(aliases.get(n, n) for n in held) for held in stated}
        moves = len(orders) > 1
        if moves:
            _refuse_left_behind(
                {key: value for key, value in kwargs.items() if key not in stored}, axes, nodes, aliases, where
            )
        order = sorted(nodes) if moves else next(iter(orders))
        for key, dims in axes.items():
            out[key] = _dref.reconcile_by_label(out[key], aliases, order, dims, f"{where}, argument {key!r}")
            for d in dims if moves else ():
                if node_order.setdefault(d, order) != order:
                    raise ValueError(
                        f"{where}, argument {key!r}: its arguments hold two sets of nodes along {d!r}, each in several orders, so the axis has no one node order. Rename the axis of one set, or declare `reconcile: none` on its arguments."
                    )
    alone = next((key for key in insisting if key not in matched), None)
    if alone is not None:
        raise ValueError(
            f"{where}, argument {alone!r}: `reconcile: by_label` lays an analysis's arguments out on one node order, matched by label, and no other argument of it names the same nodes, so there is nothing to lay this one against. Name them on each argument this one is matched with, or drop it."
        )
    return out, node_order


def _shared_names(analysis, names: dict, refs: dict) -> dict[str, str]:
    """The one name each node label of *names* (``{argument: {axis: labels}}``) goes by among the arguments of *analysis*, its own where it is left out.

    Two spellings of a region are one name where a network an argument is read from, against *refs*, gives them as aliases (:func:`tvbo.data.dataref.source_aliases`), and so are two that a third one carried here links, each to it in another network. The networks are applied in an order of their own, so the names do not depend on the order the arguments are declared in. They are read only for arguments that name equally many nodes differently, since no others can come out on one set. An axis on which two entries would go by one name is refused, and so is a network whose aliases are ambiguous, naming the reference that reads it.
    """
    sets: dict[int, dict] = {}
    for key, axes in names.items():
        for held in map(frozenset, axes.values()):
            sets.setdefault(len(held), {}).setdefault(held, set()).add(key)
    asked = {key for spelled in sets.values() if len(spelled) > 1 for keys in spelled.values() for key in keys}
    if len(asked) < 2:
        return {}
    arguments = dict(_arg_items(_slot(analysis, "arguments")))
    sources = {
        tuple(str(_slot(ref, where)) for where in ("cohort", "query", "iri", "experiment", "analysis")): ref
        for key in asked
        for ref in argument_refs(arguments[key])
    }
    maps = []
    for ref in sources.values():
        try:
            maps.append(_dref.source_aliases(ref, **refs))
        except ValueError as e:
            raise ValueError(
                f"analysis {analysis_name(analysis)!r}: its arguments name equally many entries differently, and the region aliases that could match them cannot be read from the network behind {_dref.reference_text(ref)}: {e} `reconcile: none` on that reference reads it in its stored order and asks for no aliases."
            ) from e
    shared = {label: label for axes in names.values() for held in axes.values() for label in held}
    for aliases in sorted(maps, key=lambda aliases: sorted(aliases.items())):
        shared = {label: aliases.get(name, name) for label, name in shared.items()}
    known_as: dict[str, list] = {}
    for label, name in shared.items():
        known_as.setdefault(name, []).append(label)
    for aliases in maps:
        spellings: dict[str, list] = {}
        for label in shared:
            spellings.setdefault(aliases.get(label, label), []).append(label)
        for spelled in spellings.values():
            linked = {shared[label] for label in spelled}
            kept = min(linked)
            for name in linked - {kept}:
                known_as[kept] += known_as[name]
                shared.update(dict.fromkeys(known_as.pop(name), kept))
    for key, axes in names.items():
        for d, held in axes.items():
            if len({shared[label] for label in held}) < len(set(held)):
                raise ValueError(
                    f"analysis {analysis_name(analysis)!r}, argument {key!r}: two of its entries along {d!r} name one region by the region aliases its arguments are matched through, so a name picks no single one. `reconcile: none` on its `used:` reads the array in its stored order instead."
                )
    return shared


def _named_nodes(names: dict, insisting: list) -> dict[frozenset, dict[str, list]]:
    """The axes of an analysis's arguments (*names*, ``{argument: {axis: labels}}``) grouped by the set of nodes they are matched within, ``{nodes: {argument: [axis]}}``: an axis's own names. The sets of *insisting* arguments, those that declare ``by_label``, that share a name are one, so an argument lacking a name of another is found out. An axis of any other argument that repeats a name holds something other than one entry per node and is left out."""
    of = {
        (key, d): frozenset(labels)
        for key, axes in names.items()
        for d, labels in axes.items()
        if key in insisting or len(set(labels)) == len(labels)
    }
    insisted = [axis for axis in of if axis[0] in insisting]
    for axis in insisted:
        sharing = [other for other in insisted if of[other] & of[axis]]
        of.update(dict.fromkeys(sharing, frozenset().union(*(of[other] for other in sharing))))
    groups: dict[frozenset, dict[str, list]] = {}
    for (key, d), nodes in of.items():
        groups.setdefault(nodes, {}).setdefault(key, []).append(d)
    return groups


def _refuse_unlabelled(value, where: str) -> None:
    """Refuse *value*, an argument that declares ``reconcile: by_label``, where it has no axis labelled with names or one that carries no coordinate at all, *where* naming it."""
    if not _dref.node_axes(value):
        raise ValueError(f"{where}: `reconcile: by_label` matches nodes by label, and it carries no axis labelled with names.")
    bare = [d for d in value.dims if d not in value.coords]
    if bare:
        raise ValueError(
            f"{where}: `reconcile: by_label` aligns its axes by key, and its axis {', '.join(map(repr, bare))} carries no coordinate, so it could only be paired by position. Give that axis a coordinate (the node names, or numbers on an axis that holds no nodes), or select it away with `sel`."
        )


def _refuse_left_behind(kwargs: dict, moving: dict, nodes: frozenset, aliases: dict, where: str) -> None:
    """Refuse, *where* naming the analysis, an argument of *kwargs* that would stay in its own order while the axes *moving* names (``{argument: axes}``) are laid out on *nodes* sorted: one with an axis as long as *nodes* that carries no labels (a per-node literal, the unlabelled half of a matrix), only some of the names (*aliases* applied), or other labels under the name of an axis that moves, which could only be paired with them by position."""
    import numpy as np

    moved = {d for dims in moving.values() for d in dims}
    for key, value in kwargs.items():
        if hasattr(value, "dims"):
            still = [d for d in value.dims if value.sizes[d] == len(nodes) and d not in moving.get(key, ())]
            astray = any(
                d not in value.coords or d in moved or nodes & {aliases.get(str(v), str(v)) for v in value.coords[d].values}
                for d in still
            )
        else:
            astray = len(nodes) in (value.shape if hasattr(value, "shape") else np.asarray(_plain(value), dtype=object).shape)
        if astray:
            raise ValueError(
                f"{where}, argument {key!r}: the arguments {', '.join(map(repr, moving))} name the same {len(nodes)} nodes in different orders and are laid out on one, their names sorted, and this argument has an axis of that length that does not name them, so it would be paired with them by position. "
                f"Label that axis with the nodes, give it no axis of {len(nodes)} entries, or read each argument in its stored order with `reconcile: none` on its `used:`."
            )


def _as_dataset(name: str, produced, dims=None, node_coords=None):
    """The callable's return as an xarray ``Dataset`` of ``observation__<key>`` variables.

    A mapping contributes one variable per key; a ``Dataset`` keeps its own variable names; a ``DataFrame`` contributes one variable per COLUMN, all sharing a single row dimension, so a table survives the round trip as a table rather than as an unlabelled block; anything else is a single array keyed by the analysis name. A labelled ``DataArray`` passes through with its dims and coordinates intact — that fidelity is the point, since a figure's ``encoding`` names them. An unlabelled array that is the analysis's only output takes the analysis's declared *dims*, and raises when its rank contradicts them; one that declares nothing is named ``<key>_d<i>``.

    *node_coords* is the order the analysis's arguments were moved onto, keyed by the name of each node axis that moved (:func:`_on_one_node_order`), so a returned axis of its length that carries no coordinate holds nodes in an order nothing else records. Such an axis named like one of those node axes takes the order as its coordinate, keyed by name, never by length; one under any other name is refused, naming it, so an axis that only shares the node count is never labelled with nodes, and so is a coordinate-less axis named like a node axis whose length is not the order's.
    """
    import numpy as np
    import xarray as xr

    row_dim, row_index = None, None
    if isinstance(produced, xr.Dataset):
        items = list(produced.data_vars.items())
    elif _is_dataframe(produced):
        row_dim, row_index = f"{name}_row", _row_labels(produced)
        columns = [str(c) for c in produced.columns]
        if len(set(columns)) != len(columns):
            raise ValueError(
                f"analysis {name!r}: the returned table has repeated column names "
                f"({sorted({c for c in columns if columns.count(c) > 1})}) — one column is "
                "one stored array, so a repeat would silently keep only the last."
            )
        items = [(str(c), produced[c].to_numpy()) for c in produced.columns]
    elif isinstance(produced, Mapping):
        items = list(produced.items())
    else:
        items = [(name, produced)]

    dims = [str(d) for d in dims or ()] if len(items) == 1 else []
    data_vars = {}
    for key, value in items:
        key = str(key)
        if isinstance(value, xr.DataArray):
            da = value
        else:
            arr = np.asarray(value)
            if arr.dtype == object:
                arr = _strings_or_raise(name, key, arr)
            if arr.ndim == 0:
                da = xr.DataArray(arr)
            elif row_dim is not None and arr.ndim == 1:
                da = xr.DataArray(arr, dims=[row_dim])
            elif dims:
                if arr.ndim != len(dims):
                    raise ValueError(
                        f"analysis {name!r} declares dims {dims} but its output {key!r} has rank {arr.ndim} "
                        f"with shape {arr.shape}. Correct the analysis's `dims:` to the shape its callable returns."
                    )
                da = xr.DataArray(arr, dims=dims)
            else:
                da = xr.DataArray(arr, dims=[f"{key}_d{i}" for i in range(arr.ndim)])
        data_vars[f"observation__{key}"] = da.rename(f"observation__{key}")
    if not data_vars:
        raise ValueError(f"analysis {name!r}: the callable returned nothing to persist.")
    coords = {row_dim: row_index} if row_index is not None else None
    ds = xr.Dataset(data_vars, coords=coords)
    if not node_coords:
        return ds
    lengths = {len(order) for order in node_coords.values()}
    bare = {d: size for d, size in ds.sizes.items() if d not in ds.coords and (size in lengths or d in node_coords)}
    misnamed = sorted(str(d) for d in bare if d not in node_coords)
    if misnamed:
        raise ValueError(
            f"analysis {name!r}: its arguments name the same {bare[misnamed[0]]} nodes in different orders and were laid out on one, their names sorted, and its return has axis {', '.join(map(repr, misnamed))} of that length with no coordinate, so it would be stored in that order with nothing to say which node is which. "
            f"Return it labelled, name that axis {' or '.join(map(repr, sorted(node_coords)))}, the node axis of those arguments, to take the order, or read them in their stored orders with `reconcile: none`."
        )
    misfit = next((d for d, size in bare.items() if size != len(node_coords[d])), None)
    if misfit is not None:
        outputs = sorted(str(key)[len("observation__") :] for key, da in ds.data_vars.items() if misfit in da.dims)
        raise ValueError(
            f"analysis {name!r}, output {', '.join(map(repr, outputs))}: its axis {str(misfit)!r} is named like the node axis its arguments were laid out on and has {bare[misfit]} entries with no coordinate, where their node order has {len(node_coords[misfit])} labels, so the order cannot label it. "
            "Return it labelled, or give that axis another name."
        )
    return ds.assign_coords({d: node_coords[d] for d in bare})


def _is_dataframe(obj) -> bool:
    """True for a pandas DataFrame, without importing pandas to ask."""
    return type(obj).__name__ == "DataFrame" and hasattr(obj, "columns") and hasattr(obj, "to_numpy")


def _row_labels(frame):
    """A table's index as a coordinate, or ``None`` where it is the plain 0..n-1 counter.

    A table keyed by region, parameter or condition carries its keys in the index; dropping it stores the columns without the names that say which row is which.
    """
    import numpy as np

    idx = np.asarray(frame.index.to_numpy())
    if idx.dtype.kind in "iu" and np.array_equal(idx, np.arange(len(idx))):
        return None
    return idx.astype(str) if idx.dtype == object else idx


def _strings_or_raise(name: str, key: str, arr):
    """An object array of strings becomes a string array; anything else is not storable."""
    flat = arr.ravel()
    if all(isinstance(v, str) for v in flat):  # vacuously true for an empty column, which is storable
        return arr.astype(str)
    raise TypeError(
        f"analysis {name!r}: output {key!r} is not numeric (dtype=object). "
        "Return arrays, DataArrays, strings, or scalars — a result container holds "
        "labelled numeric arrays."
    )


def _plain(value):
    """A declared literal as plain Python, with every string key spelled as `str`. Recursive because the nesting is: a mapping of mappings is one declaration, not two."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _step_record(step):
    """A procedure step as the sidecar states it: an equation by its right-hand side, a library call by its module, function and arguments, a value as written and a name it reads as ``{of: name}``."""
    call = _slot(step, "callable")
    if call is None:
        return str(_slot(_slot(step, "equation"), "rhs"))
    arguments = {
        key: {"of": str(_slot(a, "of"))} if _slot(a, "of") is not None else _plain(_slot(a, "value"))
        for key, a in _arg_items(_slot(step, "arguments"))
    }
    return {"callable": f"{_slot(call, 'module')}.{_slot(call, 'name')}", "arguments": arguments}


def _invocation_record(analysis, call, cls_ref, invoked) -> dict:
    """What the analysis invoked, as its sidecar states it: nothing for a ``table``, which the sidecar states with its digest, the right-hand side of every step and output of a ``procedure``, the ``equation`` with its mapped and aggregated axes for the declarative form, a ``callable.command`` by its templates and outputs, else the ``callable`` or ``class_call`` by module and name."""
    if _slot(analysis, "table") is not None:
        return {}
    procedure = _slot(analysis, "procedure")
    if procedure is not None:
        return {
            "procedure": {
                kind: {key: _step_record(step) for key, step in _arg_items(_slot(procedure, kind), kind)}
                for kind in ("steps", "output")
            }
        }
    equation = _slot(analysis, "equation")
    if call is None and cls_ref is None and equation is not None:
        aggregate = _slot(analysis, "aggregate")
        mapped = _mapped_axes(analysis)
        return {
            "equation": {"rhs": str(_slot(equation, "rhs"))},
            **({"apply_on_dimension": ", ".join(mapped)} if mapped else {}),
            **(
                {"aggregate": {"over": str(_slot(aggregate, "over")), "type": str(_slot(aggregate, "type", "mean"))}}
                if aggregate is not None
                else {}
            ),
        }
    command = _slot(call, "command")
    if command is not None:
        record = {
            "name": _slot(call, "name"),
            **{k: _plain(_slot(command, k)) for k in ("argv", "container", "binds") if _slot(command, k)},
        }
        outputs = _arg_items(_slot(command, "outputs"), "outputs")
        record["outputs"] = {
            key: {k: _plain(_slot(o, k)) for k in ("file", "stdout", "key", "dims") if _slot(o, k)} for key, o in outputs
        }
        return {"command": record}
    key = "class_call" if call is None and cls_ref is not None else "callable"
    return {key: {"module": _slot(invoked, "module"), "name": _slot(invoked, "name")}}


def _ref_record(used) -> dict:
    """A ``used:`` reference as a sidecar records it: where, which output, and the cohort query, each only when declared."""
    ref = {k: _slot(used, k) for k in ("experiment", "analysis", "cohort", "quantity", "iri", "output", "transform")}
    query = _slot(used, "query")
    if query is not None:
        from tvbo.data.cohort import query_entities

        ents, suffix = query_entities(query)
        ref["query"] = {**ents, **({"suffix": suffix} if suffix else {})}
    return {k: v for k, v in ref.items() if v is not None}


def _provenance(analysis, produced_keys: Iterable[str], cohorts: Mapping | None = None, axes=()) -> dict:
    """The sidecar record: what was called, with what, producing which arrays, over which *cohorts* (:func:`used_cohorts`), and the values of each swept axis of *axes* (:func:`swept_axes`) by parameter; a sweep over curated functions records them there in place of an invocation of its own."""
    call = _slot(analysis, "callable")
    args = {}
    for key, arg in _arg_items(_slot(analysis, "arguments")):
        used, stack, join = _slot(arg, "used"), _slot(arg, "stack"), _slot(arg, "join")
        if stack is not None:
            entries = [
                {
                    "labels": {str(k): _plain(_slot(v, "value")) for k, v in keyed_items(_slot(item, "labels"), "labels")},
                    "used": _ref_record(_slot(item, "used")),
                }
                for item in as_list(_slot(stack, "entries"))
            ]
            args[key] = {"stack": {"dims": [str(d) for d in as_list(_slot(stack, "dims"))], "entries": entries}}
        else:
            args[key] = {"value": _plain(_slot(arg, "value"))} if used is None else {"used": _ref_record(used)}
        if join is not None:
            args[key]["join"] = {k: _slot(join, k) for k in ("dim", "to", "tolerance") if _slot(join, k) is not None}
    cls_ref = _slot(analysis, "class_call")
    invoked = call if call is not None else cls_ref
    backend = _backend(analysis)
    swept = {axis.parameter: _plain(list(axis.values)) for axis in axes}
    return {
        "name": analysis_name(analysis),
        "label": _slot(analysis, "label"),
        "description": _slot(analysis, "description"),
        **({} if CURATED_AXIS in swept else _invocation_record(analysis, call, cls_ref, invoked)),
        **({"explorations": swept} if swept else {}),
        "backend": str(backend),
        "arguments": args,
        "outputs": sorted(str(k) for k in produced_keys),
        **(
            {"cohorts": {cid: {"dataset": c["dataset"], "n_members": len(c["members"])} for cid, c in cohorts.items()}}
            if cohorts
            else {}
        ),
    }


CURATED_AXIS = "iri"
"""The parameter of an analysis's sweep axis over curated functions: each value is the ``iri`` of the function its cell invokes (:func:`_curated_cells`)."""


def swept_axes(analysis) -> list:
    """The axes *analysis* sweeps (:func:`tvbo.run.workflow.extract_axes`, the experiment's own reader), each checked to hold one of its declared literal arguments as ``arguments.<name>``, or to be the axis :data:`CURATED_AXIS` over the curated functions it invokes.

    Raises:
        ValueError: An axis in another scope, one on an argument the analysis does not declare, one on an argument it reads through ``used:``, one with no values declared, an axis over curated functions on an analysis declaring a form or a ``skips_padding_along`` of its own, or more than one exploration, whose cells no one container could hold.
    """
    from tvbo.datamodel.dialect import ANALYSIS_FORMS
    from tvbo.run.workflow import extract_axes

    name = analysis_name(analysis)
    if len(as_list(_slot(analysis, "explorations"))) > 1:
        raise ValueError(
            f"analysis {name!r} declares more than one exploration; it writes one container, so its axes belong in one exploration's `space`."
        )
    arguments = dict(_arg_items(_slot(analysis, "arguments")))
    axes = extract_axes(analysis)
    for axis in axes:
        scope, _, argument = axis.parameter.partition(".")
        where = f"analysis {name!r} sweeps {axis.parameter!r}"
        if axis.parameter == CURATED_AXIS:
            own = [k for k in (*ANALYSIS_FORMS, "skips_padding_along") if _slot(analysis, k) not in (None, [])]
            if own:
                raise ValueError(
                    f"{where} and declares {', '.join(f'`{k}`' for k in own)} of its own; each cell invokes the curated function its `{CURATED_AXIS}` names, with the axes that function skips the padding of cells along."
                )
        elif scope != "arguments" or not argument:
            raise ValueError(
                f"{where}, but an analysis sweeps its own arguments only, each written `arguments.<name>`, or the curated functions it invokes, `{CURATED_AXIS}`."
            )
        elif argument not in arguments:
            raise ValueError(
                f"{where}, an argument it does not declare. Declare `{argument}` under `arguments:` with the value an unswept run takes."
            )
        elif _slot(arguments[argument], "used") is not None:
            raise ValueError(
                f"{where}, and that argument reads its value through `used:`, where a sweep sets its literal `value`."
            )
        if axis.runtime_sized or not axis.values:
            raise ValueError(
                f"{where} over no values it declares (a `builder`, `element_domains` or no domain); list them in `explored_values` or give it a `domain`."
            )
    return axes


def _evaluate(analysis, kwargs, node_coords):
    """One invocation of *analysis* on *kwargs*, already on one node order (:func:`_on_one_node_order`, which gave *node_coords*), as the ``Dataset`` its container holds (:func:`_as_dataset`), with the coordinates it declares (:func:`declared_coordinates`)."""
    where = f"analysis {analysis_name(analysis)!r}"
    ds = _as_dataset(analysis_name(analysis), _render(analysis, kwargs), _slot(analysis, "dims"), node_coords)
    return with_coordinates(where, ds, declared_coordinates(where, _slot(analysis, "coords"), kwargs))


def _curated_cells(analysis, axes) -> dict:
    """``{iri: (view, defaults)}`` for each curated function the :data:`CURATED_AXIS` of *axes* names (:func:`tvbo.datamodel.dialect.expand_iri`): the analysis read with that function's invocation and the axes it skips the padding of cells along (:class:`_Overlay`), and the literal values the function's own arguments carry; empty for a sweep without that axis.

    Refused, naming the analysis: an argument of the analysis that none of the functions reads (:func:`_refuse_unread`).
    """
    from tvbo.datamodel.dialect import INVOCATION_FORMS, expand_iri

    curated = {}
    for iri in next((axis.values for axis in axes if axis.parameter == CURATED_AXIS), ()):
        entry = expand_iri("Analysis", {"iri": str(iri)})
        defaults = {str(k): _slot(a, "value") for k, a in keyed_items(entry.get("arguments"), "arguments")}
        curated[iri] = (
            _Overlay(analysis, iri=iri, **{k: entry.get(k) for k in (*INVOCATION_FORMS, "skips_padding_along")}),
            {k: v for k, v in defaults.items() if v is not None},
        )
    if curated:
        _refuse_unread(
            analysis, [view for view, _ in curated.values()], [key for key, _ in _arg_items(_slot(analysis, "arguments"))]
        )
    return curated


def _cell(axes, point, invocations):
    """``(view, kwargs, node_coords)`` of one cell at *point* of the sweep *axes*: the entry of *invocations* (:func:`_invocations`) for the function the value on the :data:`CURATED_AXIS` names, ``None`` where the sweep has no such axis, each swept argument set to its value in the type its axis and declaration give it (:func:`cell_value`), and a curated function handed its argument defaults beneath the analysis's own arguments and only the arguments it reads."""
    iri = next((value for axis, value in zip(axes, point, strict=True) if axis.parameter == CURATED_AXIS), None)
    view, defaults, (kwargs, node_coords) = invocations[iri]
    cell_kwargs = {**defaults, **kwargs}
    for axis, value in zip(axes, point, strict=True):
        if axis.parameter != CURATED_AXIS:
            argument = axis.parameter.partition(".")[2]
            cell_kwargs[argument] = cell_value(kwargs[argument], value, axis)
    reads = _reads(view, list(cell_kwargs)) if iri is not None else None
    return view, cell_kwargs if reads is None else {k: v for k, v in cell_kwargs.items() if k in reads}, node_coords


def _invocations(analysis, axes, read) -> dict:
    """``{iri: (view, defaults, (kwargs, node_coords))}``: for each curated function the sweep *axes* of *analysis* invokes (:func:`_curated_cells`), and under ``None`` for the analysis's own invocation where it invokes none, its view of the analysis, the defaults of its arguments and the arguments *read* gives for that view (:func:`_kwargs_of`), read once for all the functions that skip the padding of cells along the same axes and alike run a command or not, since a command takes some of its arguments as paths."""
    readings, invocations = {}, {}
    for iri, (view, defaults) in (_curated_cells(analysis, axes) or {None: (analysis, {})}).items():
        key = (tuple(_skipped_axes(view)), _slot(_slot(view, "callable"), "command") is not None)
        if key not in readings:
            readings[key] = read(view)
        invocations[iri] = (view, defaults, readings[key])
    return invocations


def prepare_calls(analysis, refs: Mapping, read) -> None:
    """Prepare the arguments of every call the run of *analysis* against the reference context *refs* would hand a renderer (:func:`run_analysis`, :func:`reference_context`), as the run prepares them up to dispatching a call, and make none, which is what ``tvbo validate study`` checks (:func:`tvbo.utils.study_checks.binding_problems`).

    In the run's order: a clash of forms is refused (:func:`_refuse_beside`); its arguments are handed to *read* as :func:`_sweep` reads them, once for each way the functions of its sweep read them (:func:`_invocations`, :func:`_kwargs_of`), and checked across one another; then the arguments of each cell of its sweep, or of the analysis where it sweeps nothing (:func:`_cell`), have what :func:`_render` refuses before it dispatches a call refused, its callable imported to tell which arguments it reads (:func:`_reads`), and are cut to each cell of the axes it maps over (:func:`_calls`). What the run does past that is not done: a renderer's own refusals of the form it is handed, lowering a procedure or an equation and what that refuses, converting a table, and locating an interpreter ``environment`` (:func:`environment_location`). Each read loads the array it selects, so preparing takes the time and memory the run's reads take.
    """
    _refuse_beside(analysis)
    axes = swept_axes(analysis)
    invocations = _invocations(analysis, axes, functools.partial(_kwargs_of, refs=refs, read=read))
    for point in _points(analysis, axes) if axes else [()]:
        view, kwargs, _ = _cell(axes, point, invocations)
        for _ in _calls(view, kwargs):
            pass


def _sweep(analysis, axes, read):
    """*analysis* evaluated at every cell of its sweep *axes* (:func:`swept_axes`, :func:`_cell`), laid out by value, each cell's arguments read by *read* for the function it invokes, ``(kwargs, node_coords)`` as :func:`_kwargs_of` gives them, before any cell is evaluated (:func:`_invocations`).

    The exploration's ``mode`` makes the cells: ``product`` the full grid, its dims the axes in declaration order, each holding its values in the order declared (:func:`_product_grid`), as an experiment lays out its grid (:func:`tvbo.data.types.point_grid`); ``zip`` the paired values on one ``point`` dim with each axis's value as a coordinate on it. An axis the cells label alike keeps its coordinate. An axis they label with floating-point numbers that differ between cells, the frequencies of spectra swept over their FFT length or sampling rate (:func:`tvbo.codegen.dims._frequencies`), is laid out by position on ``<axis>_index`` and padded with NaN at its end to the longest cell, its labels kept as the coordinate ``<axis>`` on that axis and the swept axes they differ along, so the sweep holds the cells' bins and not the union of their frequencies, and a selection on ``<axis>`` in one cell reads that cell's frequencies; any other labelled axis is joined by label. An axis without a coordinate is padded the same way, so an output whose length follows a swept value, a window, is kept whole in every cell, and an axis some cells label and others do not is refused (:func:`_padded`).
    """
    invocations = _invocations(analysis, axes, read)
    points = _points(analysis, axes)
    cells = [_evaluate(*_cell(axes, point, invocations)) for point in points]
    return _laid_out(analysis, axes, points, cells)


def sweep_mode(analysis) -> str:
    """How the exploration of *analysis* makes its cells from its axes: ``product`` (the default) or ``zip``."""
    return str(_slot(as_list(_slot(analysis, "explorations"))[0], "mode", "product"))


def _points(analysis, axes) -> list[tuple]:
    """The cells of the sweep *axes* of *analysis*, each the tuple of its values in axis order, as its exploration's mode makes them (:func:`_sweep`).

    Raises:
        ValueError: A zip of axes of different lengths, a value listed twice on an axis of a grid, or a mode that is neither.
    """
    name, mode = analysis_name(analysis), sweep_mode(analysis)
    dims = [axis.name for axis in axes]
    values = [list(axis.values) for axis in axes]
    if mode == "zip":
        if len({len(v) for v in values}) > 1:
            raise ValueError(
                f"analysis {name!r} zips axes of different lengths ({', '.join(f'{d}: {len(v)}' for d, v in zip(dims, values, strict=True))}); a zip pairs one value of each."
            )
        return list(zip(*values, strict=True))
    if mode == "product":
        repeated = [d for d, v in zip(dims, values, strict=True) if len(set(v)) < len(v)]
        if repeated:
            raise ValueError(
                f"analysis {name!r} lists a value twice on axis {', '.join(map(repr, repeated))}; a grid keyed by value holds each value once."
            )
        return list(itertools.product(*values))
    raise ValueError(f"analysis {name!r}: exploration mode {mode!r} is neither 'product' nor 'zip'.")


def _laid_out(analysis, axes, points, cells):
    """The *cells* of the sweep *axes* of *analysis*, one at each of its *points* (:func:`_points`), laid out by value as :func:`_sweep` describes.

    *cells* is emptied once they are joined, so the sweep holds each cell only until it is joined, at its peak about twice the grid.
    """
    import xarray as xr

    from tvbo.data.types import recorded_extents

    name = analysis_name(analysis)
    dims = [axis.name for axis in axes]
    for cell in cells:
        clash = sorted({*dims, "point"} & set(map(str, cell.dims)))
        if clash:
            raise ValueError(
                f"analysis {name!r} returns an axis named {', '.join(map(repr, clash))}, a name its sweep lays the cells on; rename it."
            )
    if sweep_mode(analysis) == "product":
        return _product_grid(cells, {axis.name: list(axis.values) for axis in axes}, f"analysis {name!r}")
    padded, extents, machines = _padded_cells(cells, dims, points, f"analysis {name!r}")
    cells.clear()
    # On the point dim even where every cell holds one value, which concat would otherwise keep as a scalar.
    swept = xr.concat(padded, dim="point", join="outer", combine_attrs=_dref.joined_attrs).assign_coords(
        {d: ("point", list(column)) for d, column in zip(dims, zip(*points, strict=True), strict=True)}
    )
    del padded
    positions = [{"point": i} for i in range(len(points))]
    return _dref.with_cell_machines(recorded_extents(swept, extents, positions), machines, positions)


def _gathered(analysis, axes, parts):
    """The sweep *axes* of *analysis* laid out from the containers *parts* its fanned cells wrote (``tvbo run --analysis <name> --pin …``), as a run of the whole sweep lays it out (:func:`_laid_out`).

    A part is placed by the pins it holds, each a scalar coordinate named by the axis's parameter (:func:`run_analysis`), never by where its file sits (:func:`tvbo.data.types.place_pinned_cells`). Where the part still sweeps the axes it was not pinned on, each of its cells is read back out of its grid as it was computed (:func:`_as_written`), so the cells are laid out together as if every one had been computed in this process. The parts are read lazily, so each is held in memory only while it is joined.

    Raises:
        ValueError: An analysis that sweeps nothing, or a ``zip`` exploration, whose pinned cells are no grid; or a part that is not placed (:func:`tvbo.data.types.place_pinned_cells`).
    """
    from tvbo.data.types import open_pinned_cells, place_pinned_cells

    name = analysis_name(analysis)
    if not axes:
        raise ValueError(f"analysis {name!r} sweeps no axis, so it has no cells to gather.")
    if sweep_mode(analysis) != "product":
        raise ValueError(f"analysis {name!r} zips its axes, so its cells are pinned all at once and gathered by no grid.")
    paths = list(map(str, parts))
    declared = {axis.parameter: tuple(axis.values) for axis in axes}
    datasets, pins, fanned = open_pinned_cells(paths, declared)
    placed = place_pinned_cells(paths, pins, fanned, declared)
    swept = [axis for axis in axes if axis.parameter not in fanned]
    mapped = _mapped_axes(analysis)
    cells = {}
    for at_pins, at in placed.items():
        part = datasets[at].drop_encoding().drop_attrs(deep=False)
        pinned = dict(zip(fanned, at_pins, strict=True))
        for inner in itertools.product(*(range(len(axis.values)) for axis in swept)):
            within = dict(zip((axis.name for axis in swept), inner, strict=True))
            point = tuple(pinned[axis.parameter] if axis.parameter in pinned else within[axis.name] for axis in axes)
            cells[point] = _as_written(part.isel(within), mapped).drop_vars(list(within)) if swept else part
    grid = itertools.product(*(range(len(axis.values)) for axis in axes))
    return _laid_out(analysis, axes, _points(analysis, axes), [cells.pop(point) for point in grid])


def _as_written(cell, mapped: list):
    """*cell*, one cell read out of the grid of a sweep, as it was computed: each variable trimmed to what the cell holds where the sweep padded it, the records of what its own cells along the axes *mapped* hold kept, as the cell computed them (:func:`tvbo.data.dataref.trim_to_cell`), one the cell never wrote left out, and each axis laid out by position back on its labels (:func:`_on_own_labels`)."""
    import xarray as xr

    written = {
        key: _dref.trim_to_cell(value, mapped)
        for key, value in cell.data_vars.items()
        if all(_dref.deferred(axes, mapped) for _, axes in _dref.never_written(value))
    }
    return _on_own_labels(xr.Dataset(written, attrs=cell.attrs))


def is_persisted(analysis) -> bool:
    """Whether the analysis keeps its container under the study (``persist``, true unless declared false)."""
    return bool(_slot(analysis, "persist", True))


def run_analysis(
    analysis,
    results_root=None,
    *,
    write_root=None,
    compress: bool = True,
    datasets=None,
    source_dir=None,
    targets=None,
    parts=None,
) -> Path:
    """Execute one declared analysis and persist its result. Returns the container path.

    Its ``used:`` arguments are read from *results_root* and its container is written to *write_root*, which defaults to *results_root*: a workflow rule reads what the rules before it wrote and writes where its own output is expected. A swept analysis (:func:`swept_axes`) evaluates every cell and writes one container laid out by value (:func:`_sweep`); a ``table`` is converted by its importer (:func:`convert_table`); an analysis whose ``environment`` names an interpreter makes its calls there, located (:func:`environment_location`). *datasets* are the study's (``SimulationStudy.datasets``), needed by an analysis that reads a ``cohort``; *source_dir* is the study root a relative ``bids_root`` resolves against; *targets* are the study's ``targets:``, whose quantities a ``quantity`` reference reads.

    A cell of a fanned sweep (:func:`tvbo.run.study.pin_analysis_cell`) keeps each of its ``_pinned_axes`` as a scalar coordinate named by the axis's parameter, and its sidecar records the provenance and the pins but no digest, since the gather that reads the cell is what a study checks for staleness. Given the *parts* those cells wrote (:func:`tvbo.run.study.run_named_analyses`), the analysis lays them out into the sweep instead of computing it (:func:`_gathered`), reading none of its inputs.

    An analysis declared ``persist: false`` is written to this process's transient root for its study instead (:func:`tvbo.data.dataref.transient_root`, deleted at exit) and registered under that study, so the analyses and experiments that read it in the same run resolve it, a figure, report or kit is refused it, and nothing of it is left under the study. A persisted write drops any such registration, so what reads the analysis next reads the container under the study.
    """
    import xarray as xr
    import yaml

    from tvbo.data.experiment_result_io import write_container
    from tvbo.data.result_units import analysis_units

    name = analysis_name(analysis)
    _refuse_beside(analysis)
    table = _slot(analysis, "table")
    sha256 = table_digest(table, source_dir) if table is not None else None
    cohorts = used_cohorts(analysis, datasets, source_dir)
    axes = swept_axes(analysis)
    located = environment_location(analysis, source_dir)
    pins = getattr(analysis, "_pinned_axes", None) or {}
    if parts is not None:
        ds = _gathered(analysis, axes, parts)
    else:
        refs = reference_context(results_root, datasets, source_dir, targets)
        read = functools.partial(_kwargs_of, refs=refs)
        view = analysis if located is None else _Overlay(analysis, environment=located)
        with xr.set_options(keep_attrs=False):  # arithmetic on an input drops its unit, which the result need not be in
            if table is not None:
                node_coords = read(analysis)[1]
                ds = _as_dataset(name, convert_table(analysis, source_dir, sha256, refs), _slot(analysis, "dims"), node_coords)
            elif axes:
                ds = _sweep(view, axes, read)
            else:
                ds = _evaluate(view, *read(analysis))
        ds = ds.assign_coords(pins)

    persisted = is_persisted(analysis)
    out = results_root if write_root is None else write_root
    path = container_path(name, out if persisted else _dref.transient_root(results_root))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_container(ds, path, compress, analysis_units(analysis))
    _dref.register_transient(results_root, name, None if persisted else path)
    record = _provenance(analysis, (str(v)[len("observation__") :] for v in ds.data_vars), cohorts, axes)
    if pins:
        record["pins"] = {parameter: _plain(value) for parameter, value in pins.items()}
    else:
        # The declaration's own digest travels in the sidecar, so staleness is per analysis rather than "the spec file was touched" (see study_manifest.stale_or_missing_analyses) and the container has one companion rather than three.
        from tvbo.data.study_manifest import _analysis_fingerprint

        sources = source_digests(analysis, source_dir, sha256, targets)
        record["declaration_digest"] = _analysis_fingerprint(analysis, cohorts, sources)
        if sources:
            record["source_digests"] = sources
    if table is not None:
        record["table"] = {"source": str(_slot(table, "source")), "digest": {"SHA-256": sha256}}
    if located is not None:
        record["environment"] = located
    _dref.sidecar_path(path).write_text(yaml.safe_dump(record, sort_keys=False))
    return path


def run_analyses(
    analyses,
    results_root=None,
    *,
    write_root=None,
    compress: bool = True,
    on_start=None,
    on_done=None,
    datasets=None,
    source_dir=None,
    targets=None,
    parts=None,
) -> list[Path]:
    """Execute ``analyses`` in the given order, returning the containers written.

    *write_root*, *datasets*, *source_dir* and *targets* are handed to each :func:`run_analysis`, and to an analysis named in *parts*, ``{name: containers}``, the containers its fanned cells wrote, which it gathers.

    ``on_start(name)`` / ``on_done(name, path)`` report progress to a caller's logger without this module choosing an output style.

    Names are checked against each other first: a BIDS entity value keeps only the alphanumeric characters, so ``calcium_c10`` and ``calciumC10`` would write the same container and the second would silently replace the first.
    """
    listed = as_list(analyses)
    _reject_colliding_names([analysis_name(a) for a in listed])
    written: list[Path] = []
    for analysis in listed:
        name = analysis_name(analysis)
        if on_start:
            on_start(name)
        path = run_analysis(
            analysis,
            results_root,
            write_root=write_root,
            compress=compress,
            datasets=datasets,
            source_dir=source_dir,
            targets=targets,
            parts=(parts or {}).get(name),
        )
        written.append(path)
        if on_done:
            on_done(name, path)
    return written


def _reject_colliding_names(names) -> None:
    """Raise when two analysis names reach the same container filename."""
    from collections import defaultdict

    from tvbo.adapters.bids import entity_value

    by_value = defaultdict(list)
    for name in names:
        by_value[entity_value(name)].append(str(name))
    clashes = {value: found for value, found in by_value.items() if len(set(found)) > 1}
    if clashes:
        detail = "; ".join(
            f"{', '.join(sorted(set(found)))} -> ana-{value}_result.h5" for value, found in sorted(clashes.items())
        )
        raise ValueError(
            f"analyses whose names reach the same container: {detail}. A BIDS entity value keeps only the "
            f"alphanumeric characters, so rename one of them."
        )


def study_analyses(study) -> list:
    """A study's declared analyses as a list, whatever spelling the loader produced."""
    return as_list(_slot(study, "analyses"))
