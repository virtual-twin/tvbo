"""Write finished results as a BIDS dataset in the layout the revised BEP034 proposes, and read an experiment back from one.

In that layout `spec/sim-<label>_experiment.json` describes a simulation experiment in the format `dataset_description.json` declares (`ModelFormat`, `ModelFormatVersion`), every result file carries the entity `sim-<label>`, and a `_result.h5` container has a JSON sidecar that describes each of its arrays and points from the axis of a parameter exploration to the parameter it varies. A description in the top-level `spec/` holds for all subjects, and one in `sub-<label>/[ses-<label>/]spec/` states only what differs for that subject, or for that session of it. The connectome of an experiment is described in `spec/` too, and that description names the files that hold its arrays, in TVB-O's container or as CIFTI-2 parcellated connectivity files, so the layout needs no connectivity format of its own. BEP034 is a proposal under revision, so the layout can still change.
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
from tvbo.adapters.bids import BIDS_URI, bids_uri_path, entity_label
from tvbo.data.dataref import experiment_id, sidecar_path
from tvbo.data.matrix_io import file_slots
from tvbo.data.network_io import load_network
from tvbo.data.registry import stem_entities
from tvbo.datamodel.pydantic import version as schema_version
from tvbo.utils import NOISE_SCOPE, deep_merge
from tvbo.utils.units import time_unit_of, unit_to_symbol

MODEL_FORMAT = "TVBO"
"""The value of `ModelFormat` for descriptions that are TVB-O records serialized as JSON."""

OWN_DATASET = "bids::"
"""The prefix of a BIDS URI that addresses a file of the same dataset by its path from the dataset root."""

MAPPED_ENTITIES = frozenset({"sub", "ses", "exp", "model"})
"""The entities of a native result name the layout has a place for: `exp-` becomes `sim-`, and `model-` is dropped because the description states the model."""

NON_FINITE = {"Infinity": math.inf, "-Infinity": -math.inf, "NaN": math.nan}
"""How a description spells the numbers JSON has no token for, as strings."""

DIMENSIONS = {
    "time": "Sample time on the clock of the experiment.",
    "node": "Node of the network, by its label.",
    "node_i": "Target node of an edge, by its label.",
    "node_j": "Source node of an edge, or the second node of a node-by-node matrix, by its label.",
    "iteration": "Iteration of the algorithm, counted from 0.",
    "step": "Step of the optimization, counted from 0.",
    "stage": "Stage of a staged selection, counted from 0.",
    "subject": "Subject, by the label of its `sub-` entity.",
}
"""What each dimension holds that the result writer creates itself, for a coordinate no observation, parameter or exploration axis of the experiment describes."""

NETWORK_DATA = Path("sourcedata", "networks")
"""Where the container of a connectome is written: an input of the simulations, in the directory BIDS leaves to the files a dataset was made from."""


class Export(NamedTuple):
    """What an export wrote, each native result it left out with the reason, and each description that reads by reference what the dataset does not hold, with the places of those `used:` entries as JSON Pointers."""

    written: list[Path]
    skipped: dict[Path, str]
    references: dict[Path, list[str]]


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


def _mappings(node, path: tuple = ()):
    """Every `(path, mapping)` of nested data, a list entry under its index."""
    if isinstance(node, dict):
        yield path, node
        children = node.items()
    elif isinstance(node, list):
        children = enumerate(node)
    else:
        return
    for key, value in children:
        yield from _mappings(value, (*path, key))


def _parameters(record: dict, name: str) -> dict[tuple, dict]:
    """Each place of `record` that the dotted `name` of a parameter addresses, as `{path: mapping}`, a value that is no mapping as an empty one.

    The first segment names its owner: a top-level slot of the record, else every mapping stored under that key or carrying it as `name`; a name without a dot belongs to the dynamics. Each later segment is read directly or from a `parameters` table.
    """
    owner, *parts = name.split(".") if "." in name else ("dynamics", name)
    owners = (
        [((owner,), record[owner])]
        if owner in record
        else [(path, node) for path, node in _mappings(record) if path and (path[-1] == owner or node.get("name") == owner)]
    )
    found = {}
    for path, node in owners:
        for part in parts:
            if not isinstance(node, dict):
                break
            if part in node:
                node, path = node[part], (*path, part)
            elif isinstance(node.get("parameters"), dict) and part in node["parameters"]:
                node, path = node["parameters"][part], (*path, "parameters", part)
            else:
                break
        else:
            found[path] = node if isinstance(node, dict) else {}
    return found


def _json_pointer(path: tuple) -> str:
    """`path` as a JSON Pointer (RFC 6901)."""
    return "".join("/" + str(key).replace("~", "~0").replace("/", "~1") for key in path)


def _array_descriptions(container: Path, record: dict) -> dict:
    """The sidecar of a result container: what the file holds as `Description`, and for each array its `Dimensions`, its `Description` and `Units`, and for the axis of a parameter exploration the JSON Pointer to the parameter it varies, as `Parameter`.

    An array is described by its own attributes, else by the first of these that states a description or a label: the observation its last `__` segment names, the one parameter its name addresses, the exploration axis of its name, and `DIMENSIONS`. An observation that states neither and aggregates its sources is described by that aggregation. `Units` are the attribute's, else the declared unit, and the experiment's time unit for `time`. An axis in the scope `noise`, which stands for every noise amplitude the experiment declares, points to each of them.
    """
    axes = {
        name: axis
        for exploration in (record.get("explorations") or {}).values()
        for name, axis in (exploration.get("space") or {}).items()
    }
    observations = record.get("observations") or {}
    described = {}
    if summary := record.get("description") or record.get("label"):
        described["Description"] = summary
    with xr.open_dataset(container, engine="h5netcdf") as arrays:
        for name, array in arrays.variables.items():
            name = str(name)
            leaf = name.rsplit("__", 1)[-1]
            declared = observations.get(leaf)
            places = {} if isinstance(declared, dict) else _parameters(record, leaf)
            if len(places) == 1:
                (declared,) = places.values()
            elif not isinstance(declared, dict):
                declared = {}
            pointers = [_json_pointer(path) for path in places] if name in axes else []
            axis = axes.get(name) or {}
            aggregated = (
                f"{declared['aggregation'].capitalize()} of {', '.join(declared['source'])}."
                if declared.get("aggregation") and declared.get("source")
                else None
            )
            entry = {
                "Description": array.attrs.get("description")
                or declared.get("description")
                or declared.get("label")
                or aggregated
                or axis.get("description")
                or axis.get("label")
                or DIMENSIONS.get(leaf),
                "Units": array.attrs.get("units")
                or unit_to_symbol(declared.get("unit") or (time_unit_of(record) if leaf == "time" else None)),
                "Parameter": pointers[0]
                if len(pointers) == 1
                else pointers
                if pointers and leaf.startswith(NOISE_SCOPE)
                else None,
                "Dimensions": [str(dim) for dim in array.dims],
            }
            described[name] = {key: value for key, value in entry.items() if value not in (None, "")}
    return described


def _level(subject: str | None, session: str | None) -> tuple[str, str]:
    """The directory, from the dataset root, and the name prefix of the files of one subject and session: `sub-01/ses-pre` and `sub-01_ses-pre_`, and both empty for a group-level file."""
    parts = [f"{key}-{entity_label(key, value)}" for key, value in (("sub", subject), ("ses", session)) if value]
    return "/".join(parts), "".join(f"{part}_" for part in parts)


def export_results(source: str | Path, out: str | Path, connectome: str = "h5") -> Export:
    """Write the results of the directory `source`, as a run left them, to `out` as a BEP034 derivative dataset.

    Each `[sub-<label>_][ses-<label>_]exp-<id>_model-<name>_result.h5` becomes `[sub-<label>_][ses-<label>_]sim-<id>_result.h5` with a JSON sidecar, in `sub-<label>/[ses-<label>/]` when it has a subject, its frozen recipe becomes `spec/sim-<id>_experiment.json` (a non-finite number as its name, since JSON has no token for one), and the sidecar of its connectome companion becomes `spec/sim-<id>_network.json`, in the `spec/` of its subject or session when the results of the experiment ran on different connectomes, which the description of the experiment names by BIDS URI. The arrays of the connectome are an input of the simulation and go to `sourcedata/networks/`, where the network description names them by BIDS URI; a network that states its nodes and edges in its sidecar has none. Results of one experiment for several subjects or sessions share one description, and the file of each subject, or of each session of it, states only the values that differ; a connectome that every recipe names is written once, at the top level.

    Args:
        source: A directory of results with their frozen recipes and a `dataset_description.json`.
        out: The dataset directory to write, absent or empty.
        connectome: How the arrays of a connectome are written: `h5`, the container the run wrote, or `pconn`, a CIFTI-2 parcellated connectivity file for each dense node-by-node layer and a CSV for every other array.

    Returns:
        The files written, every `_result.h5` left out with the reason, and every description that reads by reference what the dataset does not hold (`_references`).

    Raises:
        FileExistsError: `out` holds files already.
        ValueError: `connectome` is neither `h5` nor `pconn`, `source` holds no result of a simulation experiment, or an experiment has results with and without a subject, with and without a session for one subject, or two results for one subject and session.

    A failure after writing began leaves `out` as it was found, so the export can be run again.
    """
    source, out = Path(source), Path(out)
    if connectome not in ("h5", "pconn"):
        raise ValueError(f"A connectome is written as `h5` or `pconn`, not {connectome!r}.")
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
        mixed = sorted({subject for subject, session in containers if session and (subject, None) in containers})
        if mixed:
            raise ValueError(
                f"experiment {simulation} has results with and without a session for sub-{', sub-'.join(mixed)} in {source}; a description of the subject would be read into each of its sessions."
            )

    existed = out.exists()
    try:
        written = _write_dataset(source, out, runs, connectome)
        return Export(written, skipped, _references(written))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        if existed:
            out.mkdir()
        raise


def _references(written: list[Path]) -> dict[Path, list[str]]:
    """Each description among `written` that reads by `used:` what the dataset does not hold, with the JSON Pointer of every record that does. A reference to an experiment whose result is among `written` is read from the dataset (`tvbo.data.dataref.locate_exp_container`), so it is none of them."""
    held = {stem_entities(path.stem)["sim"] for path in written if path.name.endswith("_result.h5")}
    found = {}
    for path in written:
        if path.parent.name == "spec":
            description = json.loads(path.read_text(encoding="utf-8"))
            places = [
                _json_pointer(place)
                for place, node in _mappings(description)
                if isinstance(used := node.get("used"), dict) and experiment_id(used.get("experiment")) not in held
            ]
            if places:
                found[path] = places
    return found


def _write_network(source: Path, companion: str, out: Path, described: Path, connectome: str) -> list[Path]:
    """Write the connectome `companion` of `source` as the description `described` of the dataset `out`, and return the files written.

    Its arrays go to `NETWORK_DATA` under the name of the description, which names each file by BIDS URI: the container as the run wrote it, or with `connectome` `pconn` the files a save in that format writes (`tvbo.data.network_io.save_network`). A layer the run read by reference (`used:`) is stated as the matrix the container holds for it (`Network.hold_stored_layers`), since what the reference names is no part of the dataset. A network that states its nodes and edges in its sidecar has no such file.
    """
    native = source / companion
    stated = native.with_suffix(".yaml")
    folder = out / NETWORK_DATA
    if connectome == "pconn" and native.exists():
        network = load_network(stated)
        network.hold_stored_layers()
        saved = folder / described.name
        folder.mkdir(parents=True, exist_ok=True)
        network.save(saved, binary_format="pconn", sidecar_format="json")
        sidecar = json.loads(saved.read_text(encoding="utf-8"))
        saved.unlink()
    else:
        sidecar = yaml.safe_load(stated.read_text(encoding="utf-8"))
        if "data_file" not in sidecar and not native.exists():
            return [_write_json(described, sidecar)]
        referenced = [edge for edge in sidecar.get("edges") or [] if edge.get("used")]
        held = load_network(stated).hold_stored_layers() if referenced else []
        for edge in referenced:
            if edge.get("label") in held:
                del edge["used"]
        sidecar["data_file"] = _copy(native, folder / described.with_suffix(".h5").name).name
    named = file_slots(sidecar)
    files = dict.fromkeys(folder / record[slot] for record, slot in named)
    for record, slot in named:
        record[slot] = OWN_DATASET + (NETWORK_DATA / record[slot]).as_posix()
    return [_write_json(described, sidecar), *files]


def _write_dataset(
    source: Path, out: Path, runs: dict[str, dict[tuple[str | None, str | None], Path]], connectome: str
) -> list[Path]:
    """Write the dataset of `export_results` for `runs`, the container of each subject and session of each experiment, and return the files written."""
    description = json.loads((source / "dataset_description.json").read_text(encoding="utf-8"))
    description |= {"DatasetType": "derivative", "ModelFormat": MODEL_FORMAT, "ModelFormatVersion": schema_version}
    written = [_write_json(out / "dataset_description.json", description)]
    for simulation, containers in runs.items():
        records = {}
        networks: set[Path] = set()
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
                described = (
                    out / "spec" / f"sim-{simulation}_network.json" if one_network else home / "spec" / f"{stem}_network.json"
                )
                if described not in networks:
                    networks.add(described)
                    written += _write_network(source, companion, out, described, connectome)
                record["network"]["data_file"] = OWN_DATASET + described.relative_to(out).as_posix()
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
    return written


def read_description(dataset: str | Path, simulation: str, subject: str | None = None, session: str | None = None) -> dict:
    """The description of the experiment `sim-<simulation>` in a BEP034 dataset, as one mapping.

    The values `sub-<subject>/spec/` states replace those of the top-level `spec/`, and those `sub-<subject>/ses-<session>/spec/` states replace both; a value that is a BIDS URI (`bids::<path>`, or `bids:<name>:<path>` for a dataset its `DatasetLinks` give) becomes the absolute path of that file (`tvbo.adapters.bids.bids_uri_path`), and the name of a non-finite number (`Infinity`, `-Infinity`, `NaN`) becomes that number.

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
        if BIDS_URI.fullmatch(value):
            return str(bids_uri_path(value, dataset))
        return NON_FINITE.get(value, value)

    return _mapped(description, read)


def load_experiment(dataset: str | Path, simulation: str, subject: str | None = None, session: str | None = None):
    """The `SimulationExperiment` that `read_description` describes."""
    return tvbo.SimulationExperiment.from_dict(read_description(dataset, simulation, subject, session))
