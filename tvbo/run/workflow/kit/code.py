"""The study's own Python modules, copied into the kit's `code/`."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from tvbo.run.workflow.kit.files import copy_into_bundle

logger = logging.getLogger(__name__)


def bundle_callable_modules(spec_yaml_text: str, out_dir: Path) -> bool:
    """Copy the recipe's custom callable/builder modules into the kit's ``code/``.

    A recipe references user code by bare module name (``callable: {module: my_analysis}`` / ``builder: {module: my_networks}``). Those modules are importable at emit time (on the author's ``PYTHONPATH``) but are not installed packages, so the frozen spec cannot resolve them on a compute node unless they travel with the kit. Each referenced module that resolves to a **local** ``.py`` file (not under ``site-packages``/``dist-packages`` — installed deps are provisioned via ``requirements.txt``/``environment.yml`` instead) is copied into ``code/``. Returns True if anything was bundled (the sbatch then puts ``code`` on ``PYTHONPATH``).
    """
    names = set(re.findall(r'module:\s*["\']?([A-Za-z_][\w.]*)', spec_yaml_text))
    bundled = bundle_modules(names, out_dir)
    if bundled:
        logger.info(f"bundled callable modules → code/: {', '.join(bundled)}")
    return bool(bundled)


def _module_file(name: str) -> str | None:
    """The file *name* is loaded from, found without running the module (:func:`importlib.util.find_spec`), or ``None`` when no module of that name can be found; a module already imported answers from :data:`sys.modules`, which also knows a helper its importer put on ``sys.path`` at run time."""
    import importlib.util
    import sys

    loaded = sys.modules.get(name)
    if loaded is not None:
        return getattr(loaded, "__file__", None)
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    return spec.origin if spec is not None else None


def _installed_module(name: str, f: str) -> bool:
    """Whether module *name*, loaded from file *f*, comes with the environment a kit runs in rather than with its ``code/``: the stdlib, ``tvbo`` itself, or a file under the interpreter's own roots or a ``site-packages``/``dist-packages``, which the kit's requirements provision."""
    import sys

    top = name.split(".")[0]
    if top == "tvbo" or top in sys.stdlib_module_names:
        return True
    rf = Path(f).resolve()
    roots = {Path(p).resolve() for p in (sys.base_prefix, sys.prefix, sys.exec_prefix)}
    return any(rf.is_relative_to(root) for root in roots) or bool({"site-packages", "dist-packages"} & set(rf.parts))


def _local_module(name: str, f: str | None) -> bool:
    """Whether *f*, the file module *name* loads from, is a recipe's own helper the kit has to carry: a plain local ``.py`` that is not a package's ``__init__`` and not installed (:func:`_installed_module`)."""
    return bool(f) and f.endswith(".py") and Path(f).name != "__init__.py" and not _installed_module(name, f)


def bundle_modules(names, out_dir: Path, *, seen: set[str] | None = None) -> list[str]:
    """Copy each LOCAL ``.py`` module in *names* (and its transitive local imports) into the kit's ``code/``; return the bundled filenames.

    A local module (:func:`_local_module`) is a study helper that must travel with the kit. Each is located by :func:`_module_file`, without importing it, so a module whose import fails at emit time (a dependency the emitting environment lacks) is still carried. It is still imported first, since a module may reach a helper of its own through a ``sys.path`` insert it runs on import; a failed import is reported with its error and with the warning that such helpers could not be followed; a name no module answers to is reported too, since the kit's run would fail on it. *seen* threads across calls so a study bundles its experiment callables and its figure ``code_modules`` into one ``code/`` without copying a shared helper twice.
    """
    import importlib

    seen = seen if seen is not None else set()
    bundled: list[str] = []
    code_dir = out_dir / "code"

    def _copy(name: str, f: str) -> None:
        copy_into_bundle(Path(f), code_dir / Path(f).name)
        bundled.append(Path(f).name)
        seen.add(name)

    for name in sorted(set(names)):
        if name in seen:
            continue
        f = _module_file(name)
        if f is None:
            logger.warning(
                f"the recipe names module {name!r}, which is neither on its code path nor installed, so the kit does not carry it and a run that calls it fails."
            )
            continue
        if not _local_module(name, f):
            continue  # stdlib or installed — comes from the emitted requirements, not bundled
        _copy(name, f)
        try:
            importlib.import_module(name)  # runs the sys.path inserts by which it reaches helpers of its own
            failure = None
        except Exception as exc:
            failure = exc
        for dep_name, dep_f in _local_module_deps(f, seen):
            _copy(dep_name, dep_f)
        if failure is not None:
            logger.warning(
                f"module {name!r} ({f}) is in the kit's code/ but does not import here: {type(failure).__name__}: {failure}. The node needs what it imports, and the helpers it reaches only once imported could not be followed, so the kit may still miss some of them."
            )
    return bundled


def _local_module_deps(src: str, seen: set[str]):
    """Yield (name, file) for the LOCAL, STANDALONE modules the module in *src* transitively imports.

    A callable often imports a local helper of its own (Koller's ``wave_detection_methods``), which no ``module:`` reference names and no requirement installs, so it is followed too. Each imported name is located by :func:`_module_file` and kept when it is a local module (:func:`_local_module`), the shape of a recipe's own helper, so following it makes the emitted kit self-contained without vendoring the helper into the recipe tree.
    """
    import ast

    if not src or not src.endswith(".py"):
        return
    try:
        tree = ast.parse(Path(src).read_text(encoding="utf-8"))
    except Exception:
        return
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    for name in sorted(imported):
        if name in seen:
            continue
        f = _module_file(name)
        if not _local_module(name, f):
            continue
        seen.add(name)
        yield name, f
        yield from _local_module_deps(f, seen)


def kit_imports(names, bundled: list[str]) -> list[str]:
    """The modules of *names* a kit's rules import: each carried into its ``code/`` under its own name (*bundled*, the files :func:`bundle_modules` copied) or installed (:func:`_installed_module`).

    Any other module is left out with a warning naming it: a local package, which the kit does not carry, and a module inside one, which lands in ``code/`` flat under a name it does not import as. One neither on the code path nor installed is left out too; :func:`bundle_modules` reports it, and a second time here when it became findable only once an earlier module was imported.
    """
    imports = []
    for name in names:
        f = _module_file(name)
        if f is None:
            continue
        if f"{name}.py" in bundled or _installed_module(name, f):
            imports.append(name)
        else:
            logger.warning(
                f"module {name!r} is not in the kit's code/ under its own name, so the kit's rules do not import it."
            )
    return imports
