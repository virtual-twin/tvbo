"""Sidecar I/O + cross-experiment cache for :class:`ExperimentResult`.

Lets downstream experiments depend on an upstream experiment's fitted parameters (e.g. Schirner Exp 60_A reading Exp 30's ``w_LRE``, ``w_FFI``, ``J_i`` via an ``aux_data: Reference``) without recomputing on every notebook re-execution.

Layout
------

::

    reference/exp_<id>_seed<seed>.yaml          (descriptor + provenance)
    reference/exp_<id>_seed<seed>.h5
    └── parameters/
        ├── w_LRE     (n_nodes, n_nodes)
        ├── w_FFI     (n_nodes, n_nodes)
        ├── J_i       (n_nodes,)
        └── ...

Each array is stored at the precision it was computed at, which is the precision the descriptor's ``parameters[].dtype`` reports.

Cache invalidation
------------------

- ``provenance.experiment_yaml_hash`` — SHA-256 of the normalised YAML that produced this sidecar.
- ``provenance.inputs`` — for each ``aux_data`` reference, a
  ``ReferenceFingerprint`` ``{iri, field, mtime, size, hash}``.

A cache hit requires both:

1. Current experiment YAML hash matches ``provenance.experiment_yaml_hash``.
2. For each input fingerprint, the underlying file's ``(mtime, size)`` matches (fast path). On mismatch, recompute the sha256; if THAT matches, still a hit (handles ``touch`` and rename-in-place).
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml

# YAML hashing


def hash_yaml(normalized_dict: Mapping[str, Any]) -> str:
    """Stable SHA-256 hex digest of a Python-side YAML representation.

    Uses ``yaml.safe_dump(sort_keys=True)`` so the digest only depends on semantic content, not key ordering.
    """
    blob = yaml.safe_dump(dict(normalized_dict), sort_keys=True, default_flow_style=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def file_fingerprint(path: str | os.PathLike) -> dict:
    """Return ``{mtime, size, hash}`` for a file.

    The hash is the file content's SHA-256. mtime is the POSIX timestamp.
    """
    p = Path(path)
    st = p.stat()
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return {"mtime": float(st.st_mtime), "size": int(st.st_size), "hash": h.hexdigest()}


# Sidecar I/O


def save_sidecar(
    *,
    parameters: Mapping[str, np.ndarray],
    yaml_path: str | os.PathLike,
    experiment_yaml_hash: str,
    inputs: list[dict] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
    provenance_comment: str | None = None,
) -> tuple[Path, Path]:
    """Write an ExperimentResult sidecar (yaml descriptor + h5 companion).

    Parameters
    ----------
    parameters
        ``{name: ndarray}`` — the fitted parameter arrays to cache. yaml_path
        Target ``.yaml`` path. ``.h5`` companion sits next to it (same stem). experiment_yaml_hash
        SHA-256 hex digest of the producing experiment's normalised
        YAML (see :func:`hash_yaml`).
    inputs
        List of ``ReferenceFingerprint`` dicts for each ``aux_data`` reference the producing experiment consumed. extra_metadata
        Free-form dict merged into the yaml under ``metadata:``. provenance_comment
        Optional ``#``-prefixed block prepended to the yaml.
    """
    yaml_path = Path(yaml_path)
    h5_path = yaml_path.with_suffix(".h5")
    h5_path.parent.mkdir(parents=True, exist_ok=True)

    # h5 companion
    with h5py.File(h5_path, "w") as f:
        pg = f.create_group("parameters")
        for name, arr in parameters.items():
            pg.create_dataset(name, data=np.asarray(arr))

    # yaml descriptor
    descriptor = {
        "tvbo_class": "tvbo:ExperimentResultSidecar",
        "data_file": h5_path.name,
        "parameters": [
            {"name": name, "shape": list(np.shape(arr)), "dtype": str(np.asarray(arr).dtype)}
            for name, arr in parameters.items()
        ],
        "provenance": {
            "experiment_yaml_hash": experiment_yaml_hash,
            "inputs": inputs or [],
            "generated_by": "tvbo.data.experiment_result_io.save_sidecar",
        },
    }
    if extra_metadata:
        descriptor["metadata"] = dict(extra_metadata)

    with open(yaml_path, "w") as f:
        if provenance_comment:
            f.write(provenance_comment)
        yaml.safe_dump(descriptor, f, sort_keys=False, default_flow_style=False)
    return yaml_path, h5_path


def load_sidecar(yaml_path: str | os.PathLike) -> tuple[dict, dict]:
    """Load an ExperimentResult sidecar.

    Returns:
    -------
    parameters
        ``{name: ndarray}`` — eagerly loaded numeric arrays. descriptor
        The parsed yaml descriptor (provenance + metadata).
    """
    yaml_path = Path(yaml_path).resolve()
    with open(yaml_path) as f:
        descriptor = yaml.safe_load(f) or {}
    h5_path = yaml_path.parent / descriptor["data_file"]
    parameters: dict[str, np.ndarray] = {}
    with h5py.File(h5_path, "r") as f:
        for name in f["parameters"]:
            parameters[name] = np.array(f[f"parameters/{name}"])
    return parameters, descriptor


# Cache hit/miss check


class CacheStatus:
    """Reason a cache entry was accepted or rejected."""

    HIT = "hit"
    MISS_NO_SIDECAR = "miss_no_sidecar"
    MISS_YAML_HASH = "miss_yaml_hash"
    MISS_INPUT_MTIME_SIZE = "miss_input_mtime_size"
    MISS_INPUT_HASH = "miss_input_hash"
    MISS_INPUT_MISSING = "miss_input_missing"


def check_cache(
    *,
    sidecar_yaml: str | os.PathLike,
    expected_yaml_hash: str,
    input_paths: Mapping[str, str | os.PathLike] | None = None,
) -> tuple[str, str | None]:
    """Decide whether a cached ExperimentResult sidecar is still valid.

    Parameters
    ----------
    sidecar_yaml
        Path to the candidate ``.yaml`` descriptor.
    expected_yaml_hash
        Hash of the *current* experiment YAML. If this differs from the sidecar's recorded ``experiment_yaml_hash``, cache miss. input_paths
        ``{ref_iri_or_field: path}`` mapping each input fingerprint's identifier to its current on-disk path. For each fingerprint in the sidecar, the matching ``path`` is fingerprinted and compared.

    Returns:
    -------
    status
        One of :class:`CacheStatus` constants.
    detail
        Human-readable detail (or ``None`` on hit).
    """
    sidecar_yaml = Path(sidecar_yaml)
    if not sidecar_yaml.exists():
        return CacheStatus.MISS_NO_SIDECAR, f"{sidecar_yaml} does not exist"

    with open(sidecar_yaml) as f:
        descriptor = yaml.safe_load(f) or {}
    prov = descriptor.get("provenance", {}) or {}
    recorded_hash = prov.get("experiment_yaml_hash")
    if recorded_hash != expected_yaml_hash:
        return (
            CacheStatus.MISS_YAML_HASH,
            f"yaml hash differs: cached={recorded_hash[:8]!r}, current={expected_yaml_hash[:8]!r}",
        )

    inputs = prov.get("inputs", []) or []
    input_paths = dict(input_paths or {})
    for fp in inputs:
        key = fp.get("iri") or fp.get("field") or "?"
        path = input_paths.get(key) or input_paths.get(fp.get("iri")) or input_paths.get(fp.get("field"))
        if path is None:
            # No mapping provided — skip (assume caller doesn't track this input)
            continue
        path = Path(path)
        if not path.exists():
            return CacheStatus.MISS_INPUT_MISSING, f"input {key!r}: {path} missing"
        st = path.stat()
        if float(st.st_mtime) == float(fp.get("mtime", 0)) and int(st.st_size) == int(fp.get("size", -1)):
            continue  # fast-path hit
        # mtime/size differ — recompute hash
        cur_hash = file_fingerprint(path)["hash"]
        if cur_hash != fp.get("hash"):
            return (CacheStatus.MISS_INPUT_HASH, f"input {key!r} hash mismatch (file modified)")
    return CacheStatus.HIT, None


SEPARATOR = "__"
"""The separator :func:`result_tree` splits a container variable's name on. :meth:`ExperimentResult.save` spells it as a literal ``__`` in every name it builds, so the two change together."""

RESULT_SECTIONS = {
    "integration": "integration",
    "exploration": "explorations",
    "algorithm": "algorithms",
    "optimization": "optimizations",
    "continuation": "continuations",
    "inference": "inferences",
}
"""Each section of a run's result, from its singular spelling to its plural one.

The singular is how :meth:`ExperimentResult.save` names a section in a variable's path (``optimization__…``) and an alias :class:`ExperimentResult` answers to; the plural is the :class:`SimulationExperiment` slot a recipe declares the section under (``optimizations:``) and the attribute :class:`ExperimentResult` holds it in.
"""

_SEGMENT_SLOTS = {**RESULT_SECTIONS, "observation": "observations"}
"""Every structural path segment under the recipe slot it restores to: the result sections, and ``observation``, which is structure without being a section of its own (observations hang off the run and off each fit)."""

STRUCTURAL_PREFIXES = frozenset(_SEGMENT_SLOTS) - {"exploration"}
"""The path segments the writer emits as structure that a recipe also declares, and which therefore take the recipe's spelling.

Re-spelled only where they carry children. ``exploration`` is absent because the writer names an exploration's outputs by the exploration itself, never by the section. ``estimate`` is deliberately absent: ``estimate__<param>`` is a fitted parameter the writer emits and no recipe section declares, so it has no spelling to be restored to and keeps the writer's own.
"""


PART_NAMES = frozenset({*_SEGMENT_SLOTS, "estimate", "timing", "spikes", "synapse", "event", "population", "axis_points"})
"""The first segment of each name :meth:`ExperimentResult.save` writes a part's outputs under: the result sections and ``observation``, and ``estimate``, ``timing``, ``spikes``, ``synapse``, ``event``, ``population`` and an exploration's ``axis_points``. An exploration's name is the first segment of its outputs (``<exploration>__results``), so it may take none of these (`tvbo.behaviour.experiment.SimulationExperiment.settle`)."""

AXIS_NAMES = frozenset(
    {
        *("time", "variable", "node", "node_i", "node_j", "mode", "point", "trial", "spike", "syntime"),
        *("evaluation", "part", "device", "step", "iteration", "stage", "start", "repetition", "draw", "chain", "generation"),
    }
)
"""Every axis :meth:`ExperimentResult.save` lays an output on. An exploration may take none of them as its name, since the container's tree (`tvbo.data.result_tree`) reads an exploration's outputs as a group of that name, which a coordinate of the same name would meet."""

WRITTEN_NAMES = (
    PART_NAMES
    | AXIS_NAMES
    | {
        *("results", "hypervolume", "trajectory"),
        *("history", "last_window", "selected_iteration", "selected_value", "stopped_at"),
    }
)
"""Every name :meth:`ExperimentResult.save` writes on its own account where an observation's key also lands: the first segments (:data:`PART_NAMES`) and the bare variables (an exploration's ``results`` and a search's ``hypervolume``) at the top of the container, where a sweep stores each observation under its bare key; ``trajectory`` beside the observations under ``integration``; ``results`` and ``axis_points`` beside them under an exploration; ``history``, ``last_window``, ``selected_iteration``, ``selected_value`` and ``stopped_at`` beside an algorithm's post-tuning observations; and every axis the outputs lie on (:data:`AXIS_NAMES`). An observation may not be keyed by one of them (`tvbo.behaviour.experiment.SimulationExperiment.settle`)."""


def container_name(name) -> str:
    """*name* as :meth:`ExperimentResult.save` spells it in a container: every character other than a letter, a digit or ``._-`` becomes ``_``, and runs of ``_`` collapse, so a name cannot hold the separator (:data:`SEPARATOR`), which would read back as a group nothing declared (``peak freq (Hz)`` becomes ``peak_freq_Hz_``)."""
    return re.sub(r"_+", "_", "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(name)))


def write_container(ds, path, compress: bool = True, units: Mapping[str, str | None] | None = None) -> None:
    """Write *ds* as a result container at *path*: HDF5 through h5netcdf, every variable deflated at level 4 unless *compress* is off, each array and coordinate *units* gives a unit for carrying it as its ``units`` attribute (:func:`tvbo.data.result_units.with_units`).

    Grids of trajectories and observations compress well (repeated structure, smooth fields), and level 4 is deflate's speed/size sweet spot; ``compress=False`` trades size for write speed. One self-describing format, so a write failure raises rather than falling back to a lossy one.
    """
    from tvbo.data.result_units import with_units

    encoding = {name: {"zlib": True, "complevel": 4} for name in ds.data_vars} if compress else None
    ds = with_units(ds, units or {})
    ds.to_netcdf(path, engine="h5netcdf", encoding=encoding)


def result_tree(dataset):
    """A container's flat data-variables as the nested shape the recipe declares them in.

    :meth:`ExperimentResult.save` writes every output as one data-variable named by its path with :data:`SEPARATOR` between the segments, so ``optimizations.spectral_gradient_fit.observations.peak_frequencies`` arrives as ``optimization__spectral_gradient_fit__observation__peak_frequencies``. This inverts that, restoring each structural segment (:data:`STRUCTURAL_PREFIXES`) to the recipe's own spelling.

    The result is an :class:`xarray.DataTree` — a group per path, a variable per output — so the container stays an xarray object all the way down: ``tree.optimizations.spectral_gradient_fit.observations.peak_frequencies`` and ``tree["optimizations/spectral_gradient_fit"]`` both reach it, ``.sel`` applies across the whole tree, and it writes back out with ``to_netcdf``. The container's coordinates are hoisted to the root, where every group inherits them, so node labels are declared once for the run rather than repeated on each output.

    A tree is what the container should have been written as in the first place: netCDF has groups, and encoding the hierarchy into the variable name is what makes this function necessary. An output that is both a value and a group is refused rather than resolved — the two cannot share a name, and inventing a place for one of them hides the collision instead of reporting it.
    """
    import xarray as xr

    shared = list(dataset.coords)
    groups: dict[str, dict] = {}
    for name in dataset.data_vars:
        segments = str(name).split(SEPARATOR)
        path = "/" + "/".join(_SEGMENT_SLOTS[s] if s in STRUCTURAL_PREFIXES else s for s in segments[:-1])
        da = dataset[name]
        groups.setdefault(path, {})[segments[-1]] = da.drop_vars([c for c in shared if c in da.coords])

    nodes = {"/": xr.Dataset(groups.pop("/", {}), coords=dataset.coords)}
    nodes.update({path: xr.Dataset(variables) for path, variables in groups.items()})
    try:
        return xr.DataTree.from_dict(nodes)
    except KeyError as e:
        raise ValueError(
            f"this container holds an output that is both a value and a group ({e}); one of the two has to "
            f"be renamed, because a group and a variable cannot share a name and choosing for you would hide "
            f"the collision rather than report it."
        ) from None
