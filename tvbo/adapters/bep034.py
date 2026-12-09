"""Write finished results as a BIDS dataset in the layout the revised BEP034 proposes, and read an experiment back from one.

In that layout `spec/sim-<label>_experiment.json` describes a simulation experiment in the format `dataset_description.json` declares (`ModelFormat`, `ModelFormatVersion`), every result file carries the entity `sim-<label>`, and a `_result.h5` container has a JSON sidecar that describes each of its arrays. A description in the top-level `spec/` holds for all subjects, and one in `sub-<label>/spec/` states only what differs for that subject. BEP034 is a proposal under revision, so the layout can still change.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import NamedTuple

import xarray as xr
import yaml

import tvbo
from tvbo.utils.units import unit_to_symbol

MODEL_FORMAT = "TVBO"
"""The value of `ModelFormat` for descriptions that are TVB-O records serialized as JSON."""

BIDS_URI = "bids::"
"""The prefix of a BIDS URI that addresses a file of the same dataset by its path from the dataset root."""

MAPPED_ENTITIES = frozenset({"sub", "exp", "model"})
"""The entities of a native result name the layout has a place for: `exp-` becomes `sim-`, and `model-` is dropped because the description states the model."""

BIDSIGNORE = "*_network.h5\n*_network.yaml\n"
"""The connectome container beside a result and its sidecar are in TVB-O's own format, which no BIDS rule names."""


class Export(NamedTuple):
    """What an export wrote, and each native result it left out with the reason."""

    written: list[Path]
    skipped: dict[Path, str]


def _entities(stem: str) -> dict[str, str]:
    """The `key-value` entities of a BIDS file stem, without its suffix."""
    return dict(part.split("-", 1) for part in stem.split("_")[:-1])


def _leaves(node, path: tuple = ()):
    """Every `(path, value)` of a nested mapping; a list or an empty mapping counts as one value."""
    if isinstance(node, dict) and node:
        for key, value in node.items():
            yield from _leaves(value, (*path, key))
    else:
        yield path, node


def _nested(leaves) -> dict:
    """The nested mapping that `leaves` spell out, a later leaf replacing an earlier one at the same path."""
    root: dict = {}
    for path, value in leaves:
        node = root
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    return root


def _write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _copy(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def _declared(record: dict, name: str) -> dict:
    """What `record` declares about the array `name`: the observation its last `__` segment names, or the parameter its dotted path addresses, each segment read directly or from a `parameters` table."""
    leaf = name.rsplit("__", 1)[-1]
    observation = (record.get("observations") or {}).get(leaf)
    if isinstance(observation, dict):
        return observation
    node = record if "." in leaf else record.get("dynamics")
    for part in leaf.split("."):
        if not isinstance(node, dict):
            return {}
        node = node[part] if part in node else (node.get("parameters") or {}).get(part)
    return node if isinstance(node, dict) else {}


def _array_descriptions(container: Path, record: dict) -> dict:
    """The sidecar of a result container: each array's `Dimensions`, with the `Description` and `Units` its attributes or the experiment declare."""
    described = {}
    with xr.open_dataset(container, engine="h5netcdf") as arrays:
        for name, array in arrays.variables.items():
            declared = _declared(record, str(name))
            entry = {
                "Description": array.attrs.get("description") or declared.get("description"),
                "Units": array.attrs.get("units") or unit_to_symbol(declared.get("unit")),
                "Dimensions": [str(dim) for dim in array.dims],
            }
            described[str(name)] = {key: value for key, value in entry.items() if value not in (None, "")}
    return described


def export_results(source: str | Path, out: str | Path) -> Export:
    """Write the results of the directory `source`, as a run left them, to `out` as a BEP034 derivative dataset.

    Each `[sub-<label>_]exp-<id>_model-<name>_result.h5` becomes `[sub-<label>_]sim-<id>_result.h5` with a JSON sidecar, its frozen recipe becomes `spec/sim-<id>_experiment.json`, and its connectome companion and that companion's sidecar are copied beside the result and addressed from the description by BIDS URI. Results of one experiment for several subjects share one description, and each subject's file states only the values that differ.

    Args:
        source: A directory of results with their frozen recipes and a `dataset_description.json`.
        out: The dataset directory to write, absent or empty.

    Returns:
        The files written, and every `_result.h5` left out with the reason.

    Raises:
        FileExistsError: `out` holds files already.
        ValueError: `source` holds no result of a simulation experiment, or an experiment has results with and without a subject.
    """
    source, out = Path(source), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; a dataset is written to a new directory.")
    runs: dict[str, dict[str | None, Path]] = {}
    skipped: dict[Path, str] = {}
    for container in sorted(source.glob("*_result.h5")):
        entities = _entities(container.stem)
        unmapped = sorted(set(entities) - MAPPED_ENTITIES)
        if "exp" not in entities:
            skipped[container] = "not the result of a simulation experiment"
        elif unmapped:
            skipped[container] = f"its entities {', '.join(unmapped)} have no place in the layout"
        else:
            runs.setdefault(entities["exp"], {})[entities.get("sub")] = container
    if not runs:
        raise ValueError(f"{source} holds no result of a simulation experiment (`exp-<id>_model-<name>_result.h5`).")

    description = json.loads((source / "dataset_description.json").read_text(encoding="utf-8"))
    description |= {"DatasetType": "derivative", "ModelFormat": MODEL_FORMAT, "ModelFormatVersion": tvbo.__version__}
    written = [_write_json(out / "dataset_description.json", description)]
    for simulation, containers in runs.items():
        if None in containers and len(containers) > 1:
            raise ValueError(f"experiment {simulation} has results with and without a subject in {source}.")
        records = {}
        for subject, container in containers.items():
            home = out / f"sub-{subject}" if subject else out
            stem = f"sub-{subject}_sim-{simulation}" if subject else f"sim-{simulation}"
            record = yaml.safe_load(container.with_suffix(".yaml").read_text(encoding="utf-8"))
            companion = (record.get("network") or {}).get("data_file")
            if companion:
                network = _copy(source / companion, home / f"{stem}_network.h5")
                sidecar = yaml.safe_load((source / companion).with_suffix(".yaml").read_text(encoding="utf-8"))
                sidecar["data_file"] = network.name
                network.with_suffix(".yaml").write_text(
                    yaml.safe_dump(sidecar, sort_keys=False, allow_unicode=True), encoding="utf-8"
                )
                record["network"]["data_file"] = BIDS_URI + network.relative_to(out).as_posix()
                written += [network, network.with_suffix(".yaml")]
            written.append(_copy(container, home / f"{stem}_result.h5"))
            written.append(_write_json(home / f"{stem}_result.json", _array_descriptions(container, record)))
            records[subject] = dict(_leaves(record))
        shared = [
            (path, value)
            for path, value in next(iter(records.values())).items()
            if all(path in leaves and leaves[path] == value for leaves in records.values())
        ]
        name = f"sim-{simulation}_experiment.json"
        written.append(_write_json(out / "spec" / name, _nested(shared)))
        shared_paths = {path for path, _ in shared}
        for subject, leaves in records.items():
            own = [(path, value) for path, value in leaves.items() if path not in shared_paths]
            if own:
                written.append(_write_json(out / f"sub-{subject}" / "spec" / f"sub-{subject}_{name}", _nested(own)))
    if any(path.name.endswith("_network.h5") for path in written):
        (out / ".bidsignore").write_text(BIDSIGNORE, encoding="utf-8")
        written.append(out / ".bidsignore")
    return Export(written, skipped)


def read_description(dataset: str | Path, simulation: str, subject: str | None = None) -> dict:
    """The description of the experiment `sim-<simulation>` in a BEP034 dataset, as one mapping.

    The values `sub-<subject>/spec/` states replace those of the top-level `spec/`, and a value that is a BIDS URI of the same dataset (`bids::<path>`) becomes the absolute path of that file.

    Args:
        dataset: The root of the dataset.
        simulation: The label of the `sim-` entity.
        subject: The label of the `sub-` entity whose values are merged in, if any.
    """
    dataset = Path(dataset)
    name = f"sim-{simulation}_experiment.json"
    leaves = list(_leaves(json.loads((dataset / "spec" / name).read_text(encoding="utf-8"))))
    own = dataset / f"sub-{subject}" / "spec" / f"sub-{subject}_{name}"
    if subject and own.exists():
        leaves += _leaves(json.loads(own.read_text(encoding="utf-8")))
    return _nested(
        (path, str(dataset / value.removeprefix(BIDS_URI)) if isinstance(value, str) and value.startswith(BIDS_URI) else value)
        for path, value in leaves
    )


def load_experiment(dataset: str | Path, simulation: str, subject: str | None = None):
    """The `SimulationExperiment` that `read_description` describes."""
    from tvbo import SimulationExperiment

    return SimulationExperiment.from_dict(read_description(dataset, simulation, subject))
