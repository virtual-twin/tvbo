"""The container image a job runs in."""

from __future__ import annotations

import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)


# Canonical published tvbo image. CI (``.github/workflows/docker.yml``) pushes this on every ``main``/``dev`` commit, tagged ``:<branch>``, ``:<sha>`` and ``:latest`` (default branch), and each release as its semver ``:<version>`` (:func:`container_tag`), so a registry reference tracks the source rather than a local file that goes stale.
DEFAULT_CONTAINER_IMAGE = "ghcr.io/virtual-twin/tvbo"


def container_tag(version: str) -> str:
    """The tag the docker workflow publishes the tvbo image of *version* under: the release's semver spelling (``0.9.0``, ``0.9.0-rc.1``, ``1.0.0-beta.2``), or ``latest`` for a development, post or local build, which no image is published for."""
    release = re.fullmatch(r"(\d+\.\d+\.\d+)(?:(a|b|rc)(\d+))?", version)
    if release is None:
        return "latest"
    base, kind, number = release.groups()
    return f"{base}-{ {'a': 'alpha', 'b': 'beta', 'rc': 'rc'}[kind] }.{number}" if kind else base


def default_container_tag() -> str:
    """The tag of the image built from the running CLI's source (:func:`container_tag` of its version), so a kit or a study's CI pulls that image; ``TVBO_CONTAINER_TAG`` overrides it."""
    from tvbo import __version__

    return os.environ.get("TVBO_CONTAINER_TAG") or container_tag(__version__)


def _container_repository() -> str:
    """The repository tvbo's image is pulled from: ``TVBO_CONTAINER_IMAGE``, else `DEFAULT_CONTAINER_IMAGE`."""
    return os.environ.get("TVBO_CONTAINER_IMAGE") or DEFAULT_CONTAINER_IMAGE


def _tvbo_images() -> set[str]:
    """The repositories that hold tvbo's own image: `DEFAULT_CONTAINER_IMAGE`, and the one ``TVBO_CONTAINER_IMAGE`` names when it is set."""
    return {DEFAULT_CONTAINER_IMAGE, _container_repository()}


def default_container_image() -> str:
    """``<repository>:<tag>`` of the tvbo image built from the running CLI's source, as a registry names it; each part follows its environment override (:func:`default_container_tag`, ``TVBO_CONTAINER_IMAGE``)."""
    return f"{_container_repository()}:{default_container_tag()}"


def default_container_ref() -> str:
    """The tvbo container reference used when a recipe asks for container-based execution without pinning a concrete image.

    It pulls :func:`default_container_image`, so a kit runs against the image built from the same source it was emitted with; ``TVBO_CONTAINER`` supplies a full reference verbatim instead.
    """
    return os.environ.get("TVBO_CONTAINER") or f"docker://{default_container_image()}"


_LOCAL_IMAGE_SUFFIXES = (".sif", ".simg", ".img")


_IMAGE_TRANSPORTS = ("docker-daemon:", "docker-archive:", "oci:", "oci-archive:")


def _is_bare_registry_reference(val: str) -> bool:
    """Whether *val* names a registry image without the transport that pulls it, as ``ghcr.io/org/img:tag`` or ``ubuntu:22.04`` do.

    A URI (``docker://``, ``oras://``, ``library://``), a Singularity transport (``docker-daemon:``, ``oci:`` …) or a local image file (a ``.sif``/``.simg``/``.img`` name, a path that exists, or one starting ``/``, ``.`` or ``~``) already says how to fetch it.
    """
    if "://" in val or val.startswith(_IMAGE_TRANSPORTS):
        return False
    if val.startswith(("/", ".", "~")) or val.endswith(_LOCAL_IMAGE_SUFFIXES):
        return False
    return not os.path.exists(os.path.expanduser(val))


def resolve_container_ref(raw: Any) -> str | None:
    """Resolve a recipe's declared ``container`` into a reference ``singularity exec`` / ``apptainer exec`` can pull.

    A local ``.sif``/``.simg`` path, or a reference that names its transport, passes through unchanged. A registry reference written without a transport (``ghcr.io/org/tvbo:0.7.0``, ``ubuntu``, the spellings Docker takes) gains ``docker://``, since Singularity reads a bare name as a local file path. Only tvbo's own image has its version filled in, so an unpinned request for it pulls the image built from the running CLI's source (:func:`default_container_ref`):

    - the symbolic requests ``tvbo`` / ``default``;
    - tvbo's repository written without a tag or digest (``ghcr.io/virtual-twin/tvbo``, or the repository ``TVBO_CONTAINER_IMAGE`` names), with or without ``docker://``.

    Any other reference without a tag (``ubuntu``, ``docker://rocker/r-ver``) stays untagged, so the registry's default tag applies as it would for ``docker pull``: tvbo's version is not a tag a third-party image carries.

    No container declared ⇒ ``None``: tasks run in the surrounding environment (bare, or the requirements venv ``setup.sh`` provisions — see :attr:`WorkflowPlan.needs_env_layer`). ``requirements`` are provisioned by whichever substrate the ``container`` field selects; they do NOT force a container of their own.
    """
    val = str(raw or "").strip()
    if not val:
        return None
    if val in ("tvbo", "default"):
        return default_container_ref()
    if _is_bare_registry_reference(val):
        val = f"docker://{val}"
    if val.startswith("docker://") and val.removeprefix("docker://") in _tvbo_images():
        return f"{val}:{default_container_tag()}"
    return val


def run_container(spec: dict[str, Any], block: dict[str, Any]) -> str | None:
    """The image a job runs in under the workflow *spec*: its declared ``container`` (:func:`resolve_container_ref`), unless the job's engine *block* names a run ``venv``, which wins with a notice."""
    container = resolve_container_ref(spec.get("container"))
    venv = str(block.get("venv") or "").strip()
    if container and venv:
        logger.info(f"slurm.venv set ({venv}) → running in the venv; ignoring the declared container ({container})")
        return None
    return container
