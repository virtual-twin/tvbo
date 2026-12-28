"""Code a record names: where it is fetched from, how it becomes importable and what it needs installed."""

import sys
from contextlib import contextmanager
from pathlib import Path

import yaml

from tvbo.specify.records import as_list
from tvbo.specify.sources.yaml_loader import INCLUDE_TAG


def register_recipe_code_paths(source_file, code_source=None) -> list:
    """Make a recipe's callable code importable — the ``code/`` convention, or a declared :class:`CodeSource` (a local directory or a git repository).

    A recipe references custom builders and analysis callables by bare module name (e.g. ``module: taher2019_analysis``); their directory must be on ``sys.path`` for ``import`` to resolve them. Resolution:

    1. **Explicit ``code_source``** (a ``CodeSource`` or dict on the study) — decouples the specification from where its code lives:
         * ``path`` — a directory (relative to the recipe YAML, or absolute); or
         * ``git`` — a repository shallow-cloned and cached under
           ``~/.cache/tvbo/code_sources/<url+ref hash>``, checked out at ``ref``.
       An optional ``subdir`` narrows which directory of the source is used.
    2. **Convention** (no ``code_source``) — the ``code/`` subdir beside the recipe YAML.

    Registering at load time, once and left in place (callables resolve lazily during a run), lets ``tvbo run`` / ``tvbo workflow`` and notebooks load a recipe without a ``PYTHONPATH`` prefix. The dir goes to the front of ``sys.path`` (matching ``PYTHONPATH``) and is skipped when already present.
    Returns the paths newly inserted.
    """
    entries = []
    if code_source is not None:
        resolved = resolve_code_source(code_source, source_file)
        if resolved:
            entries = [str(resolved)]
    if not entries and source_file:  # no (or empty) code_source -> code/ convention
        code_dir = Path(source_file).resolve().parent / "code"
        if code_dir.is_dir():
            entries = [str(code_dir)]

    inserted = []
    for entry in entries:
        if entry not in sys.path:
            sys.path.insert(0, entry)
            inserted.append(entry)
    return inserted


def resolve_code_source(code_source, source_file):
    """Resolve a ``CodeSource`` (local ``path`` or ``git`` repo) to a directory on disk, applying an optional ``subdir``. ``path``/``git`` are mutually exclusive."""
    from pathlib import Path

    get = code_source.get if isinstance(code_source, dict) else (lambda k: getattr(code_source, k, None))
    path, git, ref, subdir = get("path"), get("git"), get("ref"), get("subdir")
    if path and git:
        raise ValueError("CodeSource: 'path' and 'git' are mutually exclusive")
    if git:
        base = _fetch_git_code_source(git, ref)
    elif path:
        base = Path(path)
        if not base.is_absolute():
            if not source_file:
                raise ValueError(f"CodeSource: relative path {path!r} needs a recipe file to anchor to")
            base = Path(source_file).resolve().parent / base
    else:
        return None
    resolved = (Path(base) / subdir if subdir else Path(base)).resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"CodeSource resolved to a non-directory: {resolved}")
    return resolved


def _fetch_git_code_source(url, ref=None):
    """Shallow-clone (and cache) a git code source; return the local clone dir.

    Cached by ``sha1(url@ref)`` under ``$TVBO_CACHE`` (default ``~/.cache/tvbo``) so a re-run reuses the clone. A branch/tag uses ``--branch``; a bare commit (which ``--branch`` rejects) falls back to a full clone + ``checkout``. The cache is never refreshed, so a **mutable ref (branch) is pinned to its first-clone state** — pin a tag or commit for reproducibility, or delete the cache dir to re-fetch.
    """
    import hashlib
    import os
    import shutil
    import subprocess
    from pathlib import Path

    key = hashlib.sha1(f"{url}@{ref or 'HEAD'}".encode(), usedforsecurity=False).hexdigest()[:16]
    cache = Path(os.environ.get("TVBO_CACHE", Path.home() / ".cache" / "tvbo")) / "code_sources" / key
    if (cache / ".git").is_dir():
        return cache
    shutil.rmtree(cache, ignore_errors=True)  # clear any partial/corrupt leftover
    cache.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1"] + (["--branch", ref] if ref else []) + [url, str(cache)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return cache
    except FileNotFoundError as e:
        raise RuntimeError(f"CodeSource git fetch needs `git` on PATH ({url})") from e
    except subprocess.CalledProcessError as e:
        shutil.rmtree(cache, ignore_errors=True)
        if not ref:
            raise RuntimeError(f"CodeSource git fetch failed ({url}): {e.stderr}") from e
        try:  # ref may be a bare commit — clone then checkout
            subprocess.run(["git", "clone", url, str(cache)], check=True, capture_output=True, text=True)
            subprocess.run(["git", "-C", str(cache), "checkout", ref], check=True, capture_output=True, text=True)
            return cache
        except subprocess.CalledProcessError as e2:
            shutil.rmtree(cache, ignore_errors=True)
            raise RuntimeError(f"CodeSource git fetch failed ({url}@{ref}): {e2.stderr}") from e2


def environment_requirements(node) -> list:
    """The packages *node*'s own ``environment`` lists, none where it has no environment."""
    return as_list(getattr(getattr(node, "environment", None), "requirements", None))


def composed_nodes(path: Path):
    """Every node of the YAML file at *path*, its ``!include`` directives included as tagged scalars, composed without constructing anything."""
    root = yaml.compose(path.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    stack, seen = [root], set()
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        if isinstance(node, yaml.MappingNode):
            stack.extend(part for pair in node.value for part in pair)
        elif isinstance(node, yaml.SequenceNode):
            stack.extend(node.value)


def _is_file(path: Path) -> bool:
    """Whether *path* is a file, for a string that may be any scalar of a YAML document (a sentence, a number) rather than a path."""
    try:
        return path.is_file()
    except (OSError, ValueError):
        return False


def is_authored(path: Path, folder: Path) -> bool:
    """Whether *path*, a file beneath the code directory *folder*, is a study's own: neither hidden there nor in an interpreter's cache."""
    return not any(part == "__pycache__" or part.startswith(".") for part in path.relative_to(folder).parts)


def referenced_files(recipe: Path, root: Path) -> set[Path]:
    """Every file the recipe reaches: through ``!include``, or as a string value naming a file relative to the including file or to the study root, followed transitively through the YAML files among them."""
    found, queue = set(), [recipe.resolve()]
    while queue:
        path = queue.pop()
        if path in found:
            continue
        found.add(path)
        if path.suffix not in (".yaml", ".yml"):
            continue
        for node in composed_nodes(path):
            if not isinstance(node, yaml.ScalarNode):
                continue
            tag, value = node.tag, str(node.value)
            bases = [path.parent] if tag == INCLUDE_TAG else [path.parent, root]
            queue.extend(c.resolve() for c in (b / value for b in bases) if "\n" not in value and _is_file(c))
    return found


@contextmanager
def source_dir_on_path(source_dir):
    """Temporarily prepend ``source_dir`` to ``sys.path`` so modules living beside a study YAML (graph builders, transform callables) import by bare name.

    Skips insertion when ``source_dir`` is falsy or already on the path, and only removes what it added.
    """
    src = str(Path(source_dir).resolve()) if source_dir else None
    added = bool(src) and src not in sys.path
    if added:
        sys.path.insert(0, src)
    try:
        yield
    finally:
        if added:
            try:
                sys.path.remove(src)
            except ValueError:
                pass
