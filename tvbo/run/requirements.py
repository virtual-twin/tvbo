"""The packages an experiment, an analysis or a kit declares, which of them are not installed, and the check of them before a run starts."""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from tvbo.run.study.errors import StudyRunError
from tvbo.run.workflow.config import merge_workflow_spec


def _norm_requirement(item) -> dict[str, Any]:
    """Normalize a dep (``'libigl>=2.5'`` string, a dict, or a SoftwareRequirement object) into ``{package, version_spec, source_url, ecosystem, role}`` for the env-file emitters and the check before a run.

    The deprecated ``version`` pins exactly (``==<version>``) where no ``version_spec`` is given, and the deprecated ``url``, a homepage, is not an install source. A string and a requirement with no ``ecosystem`` are ``pypi``, and one with no ``role`` is ``runtime``.
    """
    if item is None:
        return {}
    if isinstance(item, str):
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*(.*)$", item)
        if not m:
            return {}
        item = {"package": m.group(1), "version_spec": m.group(2).strip() or None}
    get = item.get if isinstance(item, dict) else (lambda k, d=None: getattr(item, k, d))
    version = get("version")
    ecosystem = get("ecosystem")
    role = get("role")
    return {
        "package": get("package") or get("name"),
        "version_spec": get("version_spec") or (f"=={version}" if version else None),
        "source_url": get("source_url"),
        "ecosystem": str(getattr(ecosystem, "value", ecosystem) or "pypi"),
        "role": str(getattr(role, "value", role) or "runtime"),
    }


_WEAK_ROLES = ("dev", "optional")  # weakest first; every other role is needed to run


def _normalised(items) -> list[dict[str, Any]]:
    """Each of *items* normalised by :func:`_norm_requirement` and listed once per install (package, version, source and ecosystem), dropping any that names neither a package nor a source. A package declared in several roles keeps the strongest: any role a run needs, then ``optional``, then ``dev``."""
    strength = {role: rank for rank, role in enumerate(_WEAK_ROLES)}
    found: dict[tuple, dict[str, Any]] = {}
    for requirement in map(_norm_requirement, items):
        if not (requirement.get("package") or requirement.get("source_url")):
            continue
        install = tuple(v for k, v in requirement.items() if k != "role")
        held = found.setdefault(install, requirement)
        if strength.get(requirement["role"], len(_WEAK_ROLES)) > strength.get(held["role"], len(_WEAK_ROLES)):
            found[install] = requirement
    return list(found.values())


def _declared(node) -> Iterable:
    """The requirements every ``environment`` in *node*'s tree lists, at any depth: a study's, its analyses', experiments', observations' and continuations', and those of each function and PDE solver they use.

    A ``Provenance`` records the packages a run loaded rather than those its code needs, so no record is read, and an environment that names an interpreter of its own (:func:`tvbo.run.analysis.digests.interpreter_environment`) holds its packages there, so this interpreter and its kit are not asked for them.
    """
    from pydantic import BaseModel

    from tvbo.run.analysis.digests import interpreter_environment
    from tvbo.specify.datamodel.pydantic import Provenance
    from tvbo.specify.sources.code_source import environment_requirements

    containers = (BaseModel, dict, list, tuple)

    def walk(node) -> Iterable:
        if isinstance(node, Provenance):
            return
        if isinstance(node, BaseModel):
            if interpreter_environment(node) is None:
                yield from environment_requirements(node)
            items = (getattr(node, name) for name in type(node).model_fields if name != "environment")
        elif isinstance(node, dict):
            items = node.values()
        elif node and isinstance(node[0], containers):  # a list of numbers, such as a matrix row, holds no environment
            items = node
        else:
            return
        for item in items:
            if isinstance(item, containers):
                yield from walk(item)

    if isinstance(node, containers):
        yield from walk(node)


def declared_requirements(owner) -> list[dict[str, Any]]:
    """Every package *owner* (a study or an experiment) and everything below it declare under ``environment``, normalised (:func:`_normalised`), so the kit's requirements, the provenance record and anything else that asks what a study's code needs read one answer."""
    return _normalised(_declared(owner))


def pip_spec(requirement: dict[str, Any]) -> str | None:
    """A normalised requirement (:func:`_norm_requirement`) as pip installs it, ``pkg>=x`` or its source URL; None for a package of another ecosystem, which is not pip's to install."""
    if requirement.get("ecosystem", "pypi") != "pypi":
        return None
    if requirement.get("source_url"):
        return str(requirement["source_url"])
    package = requirement.get("package")
    return f"{package}{requirement.get('version_spec') or ''}" if package else None


def required(owner, workflow_spec: dict[str, Any], declared: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """What a run of *owner* needs installed: the ``requirements`` of its *workflow_spec* where that block sets them, which replace the declared ones, else :func:`declared_requirements`, or *declared* where the caller already read them; never a ``dev`` package, which is needed to build rather than to run."""
    from tvbo.specify.records import as_list

    if workflow_spec.get("requirements"):
        declared = _normalised(as_list(workflow_spec["requirements"]))
    elif declared is None:
        declared = declared_requirements(owner)
    return [r for r in declared if r["role"] != "dev"]


def unmet_requirements(*owners) -> list[tuple[str, str]]:
    """Each ``pypi`` package a run of *owners* needs that this interpreter lacks or holds at a version its ``version_spec`` excludes, as its pip spec and why.

    What a run needs is what a kit of each owner installs (:func:`required` under each experiment's ``workflow`` block merged onto the study's, or under the owner's own block when it holds no experiments, and the ``requirements`` each analysis's block sets, :func:`kit_requirements`) but the ``optional`` packages, which the run uses where they are installed.
    """
    from importlib.metadata import PackageNotFoundError, version

    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.version import InvalidVersion

    from tvbo.specify.records import as_list

    needs = []
    for owner in owners:
        own = declared_requirements(owner)
        blocks = [merge_workflow_spec(owner, e) for e in as_list(getattr(owner, "experiments", None))] or [
            merge_workflow_spec(owner)
        ]
        needs += [r for block in blocks for r in required(owner, block, own)]
        needs += [
            r for a in as_list(getattr(owner, "analyses", None)) for r in required(owner, merge_workflow_spec(owner, a), [])
        ]
    unmet = []
    for requirement in _normalised(needs):
        spec, package, version_spec = pip_spec(requirement), requirement.get("package"), requirement.get("version_spec")
        if spec is None or package is None or requirement["role"] == "optional":
            continue
        try:
            installed = version(package)
        except PackageNotFoundError:
            unmet.append((spec, "not installed"))
            continue
        if not version_spec:
            continue
        try:
            if not SpecifierSet(version_spec).contains(installed, prereleases=True):
                unmet.append((spec, f"{installed} installed"))
        except InvalidSpecifier:
            unmet.append((spec, f"`{version_spec}` is not a version specifier"))
        except InvalidVersion:
            unmet.append((spec, f"{installed} installed, which is not a PEP 440 version"))
    return unmet


def kit_requirements(plans, extra: Iterable[dict[str, Any]] = ()) -> list[dict[str, Any]]:
    """What the one environment of a kit running every rule of *plans* needs: each plan's requirements (its workflow block's where it sets them, else the declared ones) and the *extra* its other rules' blocks set, such as an analysis's, listed once."""
    return _normalised([*(r for p in plans for r in p.requirements), *extra])


def require_declared(*owners) -> None:
    """Refuse, before anything runs, a run of *owners* whose environments declare a ``pypi`` package this interpreter lacks or holds at a version they exclude, naming each and the command that installs them. Each owner is an experiment run on its own or a study holding only what the run runs (:func:`tvbo.run.study.analyses.run_scope`), so a package of an experiment, analysis or sub-study the run leaves out is not asked for.

    Raises:
        StudyRunError: A declared package is missing or at an excluded version.
    """
    unmet = unmet_requirements(*owners)
    if unmet:
        listed = ", ".join(f"{spec} ({why})" for spec, why in unmet)
        install = " ".join(shlex.quote(spec) for spec, _ in unmet)
        raise StudyRunError(
            f"this environment lacks packages the spec declares: {listed}. Install them with `pip install {install}`, or pass `--container` an image that holds them."
        )


_DECLARED_CHECKED: ContextVar[bool] = ContextVar("tvbo_declared_checked", default=False)


@contextmanager
def declared_checked(*owners):
    """The scope of a run of *owners*, whose declared packages are checked on entry (:func:`require_declared`) unless a run enclosing it checked its own; nothing run inside asks again, since a study's ``workflow`` may replace the packages one of its experiments declares (:func:`required`)."""
    if _DECLARED_CHECKED.get():
        yield
        return
    require_declared(*owners)
    token = _DECLARED_CHECKED.set(True)
    try:
        yield
    finally:
        _DECLARED_CHECKED.reset(token)
