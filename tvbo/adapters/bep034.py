"""Write finished results as a BIDS dataset in the layout the revised BEP034 proposes, and read an experiment back from one.

In that layout `spec/sim-<label>_experiment.json` describes a simulation experiment in the format `dataset_description.json` declares (`ModelFormat`, `ModelFormatVersion`), every result file carries the entity `sim-<label>`, and a `_result.h5` container has a JSON sidecar that describes each of its arrays. A description in the top-level `spec/` holds for all subjects, and one in `sub-<label>/[ses-<label>/]spec/` states only what differs for that subject, or for that session of it. BEP034 is a proposal under revision, so the layout can still change.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import NamedTuple

import xarray as xr
import yaml

import tvbo
from tvbo.data.dataref import sidecar_path
from tvbo.data.registry import stem_entities
from tvbo.datamodel.pydantic import version as schema_version
from tvbo.utils import deep_merge
from tvbo.utils.study_layout import is_network_companion
from tvbo.utils.units import unit_to_symbol

MODEL_FORMAT = "TVBO"
"""The value of `ModelFormat` for descriptions that are TVB-O records serialized as JSON."""

BIDS_URI = "bids::"
"""The prefix of a BIDS URI that addresses a file of the same dataset by its path from the dataset root."""

MAPPED_ENTITIES = frozenset({"sub", "ses", "exp", "model"})
"""The entities of a native result name the layout has a place for: `exp-` becomes `sim-`, and `model-` is dropped because the description states the model."""

NON_FINITE = {"Infinity": math.inf, "-Infinity": -math.inf, "NaN": math.nan}
"""How a description spells the numbers JSON has no token for, as strings."""

BIDSIGNORE = "*_network.h5\n*_network.yaml\n"
"""The connectome container beside a result and its sidecar are in TVB-O's own format, which no BIDS rule names."""


class Export(NamedTuple):
    """What an export wrote, and each native result it left out with the reason."""

    written: list[Path]
    skipped: dict[Path, str]


def _leaves(node, path: tuple = ()):
    """Every `(path, value)` of a nested mapping; a list or an empty mapping below the root counts as one value, and an empty root has none."""
    if isinstance(node, dict) and (node or not path):
        for key, value in node.items():
            yield from _leaves(value, (*path, key))
    else:
        yield path, node


def _nested(leaves: dict) -> dict:
    """The nested mapping that `leaves`, each value under its path, spell out."""
    root: dict = {}
    for path, value in leaves.items():
        node = root
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    return root


def _mapped(node, scalar):
    """`node` with `scalar` applied to every value that is neither a mapping nor a list."""
    if isinstance(node, dict):
        return {key: _mapped(value, scalar) for key, value in node.items()}
    if isinstance(node, list):
        return [_mapped(value, scalar) for value in node]
    return scalar(node)


def _spelled(value):
    """`value` as JSON can spell it: a non-finite number becomes its name in `NON_FINITE`."""
    if isinstance(value, float) and not math.isfinite(value):
        return json.dumps(value)
    return value


def _write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_mapped(data, _spelled), indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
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
            name = str(name)
            declared = _declared(record, name)
            entry = {
                "Description": array.attrs.get("description") or declared.get("description"),
                "Units": array.attrs.get("units") or unit_to_symbol(declared.get("unit")),
                "Dimensions": [str(dim) for dim in array.dims],
            }
            described[name] = {key: value for key, value in entry.items() if value not in (None, "")}
    return described


def _level(subject: str | None, session: str | None) -> tuple[str, str]:
    """The directory, from the dataset root, and the name prefix of the files of one subject and session: `sub-01/ses-pre` and `sub-01_ses-pre_`, and both empty for a group-level file."""
    parts = [f"{key}-{value}" for key, value in (("sub", subject), ("ses", session)) if value]
    return "/".join(parts), "".join(f"{part}_" for part in parts)


def export_results(source: str | Path, out: str | Path) -> Export:
    """Write the results of the directory `source`, as a run left them, to `out` as a BEP034 derivative dataset.

    Each `[sub-<label>_][ses-<label>_]exp-<id>_model-<name>_result.h5` becomes `[sub-<label>_][ses-<label>_]sim-<id>_result.h5` with a JSON sidecar, in `sub-<label>/[ses-<label>/]` when it has a subject, its frozen recipe becomes `spec/sim-<id>_experiment.json` (a non-finite number as its name, since JSON has no token for one), and its connectome companion and that companion's sidecar are copied beside the result and addressed from the description by BIDS URI (a network that states its nodes and edges in the sidecar has no container, and the sidecar is addressed). Results of one experiment for several subjects or sessions share one description, and the file of each subject, or of each session of it, states only the values that differ; a connectome that every subject's recipe names is written once, at the dataset root.

    Args:
        source: A directory of results with their frozen recipes and a `dataset_description.json`.
        out: The dataset directory to write, absent or empty.

    Returns:
        The files written, and every `_result.h5` left out with the reason.

    Raises:
        FileExistsError: `out` holds files already.
        ValueError: `source` holds no result of a simulation experiment, or an experiment has results with and without a subject, or two results for one subject and session.

    A failure after writing began leaves `out` as it was found, so the export can be run again.
    """
    source, out = Path(source), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; a dataset is written to a new directory.")
    runs: dict[str, dict[tuple[str | None, str | None], Path]] = {}
    skipped: dict[Path, str] = {}
    for container in sorted(source.glob("*_result.h5")):
        entities = stem_entities(container.stem)
        if "exp" not in entities:
            skipped[container] = "not the result of a simulation experiment"
        elif unmapped := sorted(set(entities) - MAPPED_ENTITIES):
            skipped[container] = f"its entities {', '.join(unmapped)} have no place in the layout"
        elif "ses" in entities and "sub" not in entities:
            skipped[container] = "its session has no subject"
        else:
            level = (entities.get("sub"), entities.get("ses"))
            first = runs.setdefault(entities["exp"], {}).setdefault(level, container)
            if first != container:
                raise ValueError(
                    f"experiment {entities['exp']} has two results for one subject and session in {source}: {first.name} and {container.name}."
                )
    if not runs:
        raise ValueError(f"{source} holds no result of a simulation experiment (`exp-<id>_model-<name>_result.h5`).")
    for simulation, containers in runs.items():
        if (None, None) in containers and len(containers) > 1:
            raise ValueError(f"experiment {simulation} has results with and without a subject in {source}.")

    existed = out.exists()
    try:
        return Export(_write_dataset(source, out, runs), skipped)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        if existed:
            out.mkdir()
        raise


def _write_network(source: Path, companion: str, described: Path) -> list[Path]:
    """Write the connectome `companion` of `source` as the sidecar `described` with its container beside it, and return the files written, the one a description addresses last. A network that states its nodes and edges in the sidecar has no container."""
    native = source / companion
    sidecar = yaml.safe_load(native.with_suffix(".yaml").read_text(encoding="utf-8"))
    files = [described]
    if "data_file" in sidecar or native.exists():
        files.append(_copy(native, described.with_suffix(".h5")))
        sidecar["data_file"] = files[-1].name
    described.parent.mkdir(parents=True, exist_ok=True)
    described.write_text(yaml.safe_dump(sidecar, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return files


def _write_dataset(source: Path, out: Path, runs: dict[str, dict[tuple[str | None, str | None], Path]]) -> list[Path]:
    """Write the dataset of `export_results` for `runs`, the container of each subject and session of each experiment, and return the files written."""
    description = json.loads((source / "dataset_description.json").read_text(encoding="utf-8"))
    description |= {"DatasetType": "derivative", "ModelFormat": MODEL_FORMAT, "ModelFormatVersion": schema_version}
    written = [_write_json(out / "dataset_description.json", description)]
    for simulation, containers in runs.items():
        records = {}
        networks: dict[Path, Path] = {}
        natives = {
            level: yaml.safe_load(sidecar_path(container).read_text(encoding="utf-8"))
            for level, container in containers.items()
        }
        one_network = (
            len(natives) > 1 and len({(record.get("network") or {}).get("data_file") for record in natives.values()}) == 1
        )
        for level, container in containers.items():
            directory, prefix = _level(*level)
            home = out / directory
            stem = f"{prefix}sim-{simulation}"
            record = natives[level]
            companion = (record.get("network") or {}).get("data_file")
            if companion:
                described = out / f"sim-{simulation}_network.yaml" if one_network else home / f"{stem}_network.yaml"
                if described not in networks:
                    files = _write_network(source, companion, described)
                    networks[described] = files[-1]
                    written += files
                record["network"]["data_file"] = BIDS_URI + networks[described].relative_to(out).as_posix()
            written.append(_copy(container, home / f"{stem}_result.h5"))
            written.append(_write_json(home / f"{stem}_result.json", _array_descriptions(container, record)))
            records[level] = dict(_leaves(record))
        first, *others = records.values()
        shared = {
            path: value for path, value in first.items() if all(path in leaves and leaves[path] == value for leaves in others)
        }
        name = f"sim-{simulation}_experiment.json"
        written.append(_write_json(out / "spec" / name, _nested(shared)))
        for level, leaves in records.items():
            directory, prefix = _level(*level)
            own = {path: value for path, value in leaves.items() if path not in shared}
            if own:
                written.append(_write_json(out / directory / "spec" / f"{prefix}{name}", _nested(own)))
    if any(map(is_network_companion, written)):
        (out / ".bidsignore").write_text(BIDSIGNORE, encoding="utf-8")
        written.append(out / ".bidsignore")
    return written


def read_description(dataset: str | Path, simulation: str, subject: str | None = None, session: str | None = None) -> dict:
    """The description of the experiment `sim-<simulation>` in a BEP034 dataset, as one mapping.

    The values `sub-<subject>/spec/` states replace those of the top-level `spec/`, and those `sub-<subject>/ses-<session>/spec/` states replace both; a value that is a BIDS URI of the same dataset (`bids::<path>`) becomes the absolute path of that file, and the name of a non-finite number (`Infinity`, `-Infinity`, `NaN`) becomes that number.

    Args:
        dataset: The root of the dataset.
        simulation: The label of the `sim-` entity.
        subject: The label of the `sub-` entity whose values are merged in, if any.
        session: The label of the `ses-` entity of that subject whose values are merged in, if any.

    Raises:
        FileNotFoundError: The dataset has no `sub-<subject>` directory, or that subject no `ses-<session>` directory.
        ValueError: A session is named without its subject.
    """
    if session and not subject:
        raise ValueError(f"the session {session!r} is one of a subject's, so name the subject too.")
    dataset = Path(dataset).resolve()
    name = f"sim-{simulation}_experiment.json"
    description = json.loads((dataset / "spec" / name).read_text(encoding="utf-8"))
    levels = [(subject, None)] if subject else []
    if session:
        levels.append((subject, session))
    for level in levels:
        directory, prefix = _level(*level)
        if not (dataset / directory).is_dir():
            raise FileNotFoundError(f"{dataset} has no {'session' if level[1] else 'subject'} {directory}.")
        own = dataset / directory / "spec" / f"{prefix}{name}"
        if own.exists():
            description = deep_merge(description, json.loads(own.read_text(encoding="utf-8")))

    def read(value):
        if not isinstance(value, str):
            return value
        if value.startswith(BIDS_URI):
            return str(dataset / value.removeprefix(BIDS_URI))
        return NON_FINITE.get(value, value)

    return _mapped(description, read)


def load_experiment(dataset: str | Path, simulation: str, subject: str | None = None, session: str | None = None):
    """The `SimulationExperiment` that `read_description` describes."""
    return tvbo.SimulationExperiment.from_dict(read_description(dataset, simulation, subject, session))
