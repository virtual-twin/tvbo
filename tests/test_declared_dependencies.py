"""Every third-party package tvbo imports must be declared in ``pyproject.toml``, as a dependency or in an extra.

0.9.2 imported Pydantic in the generated datamodel without declaring it; it installed only because another dependency pulled it in, and CI, which installs the checkout with its extras, never noticed. The imports are read off the source, so the check holds whichever packages the environment running it has installed.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO_ROOT = Path(__file__).parent.parent

DISTRIBUTION_OF = {
    "PIL": "pillow",
    "bids": "pybids",
    "igl": "libigl",
    "lems": "pylems",
    "mpl_toolkits": "matplotlib",
    "skfem": "scikit-fem",
    "tvb": "tvb-library",
    "yaml": "pyyaml",
}
"""Import names that differ from the name of the distribution providing them."""

TEMPLATES = ("*.py.mako", "*.md.mako", "*.qmd.tmpl")
"""Templates whose Python a generated script or a rendered report runs; Julia templates are left out."""

PROVISIONED = {"auto": "Auto-07p is not on PyPI; `tvbo install auto7p` builds it from source"}
"""Imports of packages tvbo provisions outside pip, with the reason."""


def _declared() -> set[str]:
    """The distributions ``[project]`` declares, as dependencies or in any extra."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = [*project["dependencies"], *(r for extra in project["optional-dependencies"].values() for r in extra)]
    return {canonicalize_name(Requirement(r).name) for r in requirements}


def _imports() -> dict[str, set[str]]:
    """Each top-level module an absolute import in ``tvbo/`` names, or an import line of a template whose Python the generated code or a rendered report runs (``*.py.mako``, ``*.md.mako``, ``*.qmd.tmpl``), with the files importing it."""
    found: dict[str, set[str]] = {}
    for path in (REPO_ROOT / "tvbo").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                found.setdefault(name.partition(".")[0], set()).add(str(path.relative_to(REPO_ROOT)))
    for path in (p for pattern in TEMPLATES for p in (REPO_ROOT / "tvbo").rglob(pattern)):
        for name in re.findall(r"^\s*(?:import|from)\s+([A-Za-z_]\w*)", path.read_text(encoding="utf-8"), re.MULTILINE):
            found.setdefault(name, set()).add(str(path.relative_to(REPO_ROOT)))
    return found


def test_every_imported_package_is_declared():
    imports = _imports()
    assert "numpy" in imports, "no imports found — the scan of tvbo/ stopped matching it"
    declared = _declared()
    own = {"tvbo", *sys.stdlib_module_names, *PROVISIONED}
    undeclared = {
        name: sorted(files)
        for name, files in sorted(imports.items())
        if name not in own and canonicalize_name(DISTRIBUTION_OF.get(name, name)) not in declared
    }
    assert not undeclared, (
        f"imported but declared in no dependency or extra of pyproject.toml (or name the distribution in DISTRIBUTION_OF): {undeclared}"
    )
