"""Write finished results as a BIDS dataset in the layout the revised BEP034 proposes; `tvbo.SimulationExperiment.from_bids` reads an experiment back from one.

In that layout `spec/sim-<label>_experiment.json` describes a simulation experiment in the format `dataset_description.json` declares (`ModelFormat`, `ModelFormatVersion`), every result file carries the entity `sim-<label>`, and a `_result.h5` container has a JSON sidecar that describes each of its arrays and points from the axis of a parameter exploration to the parameter it varies. A description in the top-level `spec/` holds for all subjects, and one in `sub-<label>/[ses-<label>/]spec/` states only what differs for that subject, or for that session of it. The dynamics and the network of an experiment are described in `spec/` too, once for the experiments that share them, which name them by `iri`; the network description names the files that hold its arrays, in TVB-O's container or as CIFTI-2 parcellated connectivity files, so the layout needs no connectivity format of its own. BEP034 is a proposal under revision, so the layout can still change.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from typing import NamedTuple

import xarray as xr
import yaml

from tvbo.explore.database import stem_entities
from tvbo.specify.datamodel.pydantic import version as schema_version
from tvbo.specify.elaboration.noise import NOISE_SCOPE
from tvbo.specify.records import deep_merge
from tvbo.specify.sources.bids import bids_uri, level_path, map_scalars
from tvbo.specify.sources.csv_arrays import file_slots
from tvbo.specify.sources.network_io import load_network
from tvbo.specify.sources.network_sidecar import CONNECTIVITY_SLOTS
from tvbo.specify.sources.references import experiment_id
from tvbo.specify.sources.result_records import sidecar_path
from tvbo.specify.units import time_unit_of
from tvbo.specify.units.spellings import unit_to_symbol

MODEL_FORMAT = "TVBO"
"""The value of `ModelFormat` for descriptions that are TVB-O records serialized as JSON."""

MAPPED_ENTITIES = frozenset({"sub", "ses", "exp", "model"})
"""The entities of a native result name the layout has a place for: `exp-` becomes `sim-`, and `model-` is dropped because the description states the model."""

DIMENSIONS = {
    "time": "Sample time on the clock of the experiment.",
    "node": "Node of the network, by its label.",
    "node_i": "Target node of an edge, or the first node of a node-by-node matrix, by its label.",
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


def _spelled(value):
    """`value` as JSON can spell it: a non-finite number becomes its name in `tvbo.specify.sources.bids.NON_FINITE`."""
    if isinstance(value, float) and not math.isfinite(value):
        return json.dumps(value)
    return value


def _write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(map_scalars(data, _spelled), indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def _modules(node) -> set[str]:
    """The module of every callable `node` names by `module:`."""
    if isinstance(node, dict):
        own = {node["module"]} if isinstance(node.get("module"), str) else set()
        return own.union(*map(_modules, node.values()))
    if isinstance(node, list):
        return set().union(*map(_modules, node))
    return set()


def _write_code(code: Path, out: Path, natives: dict[str, dict]) -> list[Path]:
    """Copy to `out/code/` each module or package of the directory `code` that a description of `natives` names, with the modules and packages of `code` it imports, and return the files written; a module `code` does not hold is left to the environment, and so is one only imported dynamically (`importlib`)."""

    def own(name: str) -> Path | None:
        top = name.split(".")[0]
        if (code / top / "__init__.py").is_file():
            return code / top
        path = code / f"{top}.py"
        return path if path.is_file() else None

    def files(path: Path) -> list[Path]:
        if path.is_file():
            return [path]
        return sorted(file for file in path.rglob("*") if file.is_file() and "__pycache__" not in file.parts)

    todo, copied = [path for path in map(own, _modules(natives)) if path], set()
    while todo:
        path = todo.pop()
        if path in copied:
            continue
        copied.add(path)
        for source in (file for file in files(path) if file.suffix == ".py"):
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"), filename=str(source))):
                if isinstance(node, ast.Import):
                    todo += filter(None, (own(alias.name) for alias in node.names))
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    todo += filter(None, [own(node.module)])
    return [_copy(source, out / "code" / source.relative_to(code)) for path in sorted(copied) for source in files(path)]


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


def export_results(source: str | Path, out: str | Path, connectome: str = "h5", code: str | Path | None = None) -> Export:
    """Write the results of the directory `source`, as a run left them, to `out` as a BEP034 derivative dataset.

    Each `[sub-<label>_][ses-<label>_]exp-<id>_model-<name>_result.h5` becomes `[sub-<label>_][ses-<label>_]sim-<id>_result.h5` with a JSON sidecar, in `sub-<label>/[ses-<label>/]` when it has a subject, its frozen recipe becomes `spec/sim-<id>_experiment.json` (a non-finite number as its name, since JSON has no token for one), and its dynamics and its network become `spec/desc-<name>_dynamics.json` (`_write_dynamics`) and a network description (`_write_networks`), which the description of the experiment names by `iri` as BIDS URIs, stating beside each only its own values. The arrays of a network are an input of the simulation and go to `sourcedata/networks/`, where the network description names them by BIDS URI; a network that states its nodes and edges in its sidecar has none. Results of one experiment for several subjects or sessions share one description, and the file of each subject, or of each session of it, states only the values that differ.

    Args:
        source: A directory of results with their frozen recipes and a `dataset_description.json`.
        out: The dataset directory to write, absent or empty.
        connectome: How the arrays of a connectome are written: `h5`, the container the run wrote, or `pconn`, a CIFTI-2 parcellated connectivity file for each dense node-by-node layer and a CSV for every other array.
        code: The directory of the study's own modules, such as its `code/`. Each module of it that a description names (`module:`), with the modules of it that one imports, is copied to the dataset's `code/`, where `SimulationExperiment.from_bids` finds it.

    Returns:
        The files written, every `_result.h5` left out with the reason, and every description that reads by reference what the dataset does not hold (`_references`).

    Raises:
        FileExistsError: `out` holds files already.
        FileNotFoundError: `code` is given and is no directory.
        ValueError: `connectome` is neither `h5` nor `pconn`, `source` holds no result of a simulation experiment, or an experiment has results with and without a subject, with and without a session for one subject, or two results for one subject and session.

    A failure after writing began leaves `out` as it was found, so the export can be run again.
    """
    source, out, code = Path(source), Path(out), Path(code) if code else None
    if connectome not in ("h5", "pconn"):
        raise ValueError(f"A connectome is written as `h5` or `pconn`, not {connectome!r}.")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; a dataset is written to a new directory.")
    if code and not code.is_dir():
        raise FileNotFoundError(f"{code} is no directory of the study's code.")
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
        written = _write_dataset(source, out, runs, connectome, code)
        return Export(written, skipped, _references(written))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        if existed:
            out.mkdir()
        raise


def _references(written: list[Path]) -> dict[Path, list[str]]:
    """Each description among `written` that reads by `used:` what the dataset does not hold, with the JSON Pointer of every record that does. A reference to an experiment whose result is among `written` is read from the dataset (`tvbo.specify.sources.containers.locate_exp_container`), so it is none of them."""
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

    Its arrays go to `NETWORK_DATA` under the name of the description, which names each file by BIDS URI: the container as the run wrote it, or with `connectome` `pconn` the files a save in that format writes (`tvbo.specify.sources.network_io.save_network`). A layer the run read by reference (`used:`) is stated as the matrix the container holds for it (`Network.hold_stored_layers`), since what the reference names is no part of the dataset. A network that states its nodes and edges in its sidecar has no such file.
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
        record[slot] = bids_uri(NETWORK_DATA / record[slot])
    return [_write_json(described, sidecar), *files]


def _write_dataset(
    source: Path, out: Path, runs: dict[str, dict[tuple[str | None, str | None], Path]], connectome: str, code: Path | None
) -> list[Path]:
    """Write the dataset of `export_results` for `runs`, the container of each subject and session of each experiment, and return the files written."""
    description = json.loads((source / "dataset_description.json").read_text(encoding="utf-8"))
    description |= {"DatasetType": "derivative", "ModelFormat": MODEL_FORMAT, "ModelFormatVersion": schema_version}
    written = [_write_json(out / "dataset_description.json", description)]
    natives = {
        simulation: {
            level: yaml.safe_load(sidecar_path(container).read_text(encoding="utf-8"))
            for level, container in containers.items()
        }
        for simulation, containers in runs.items()
    }
    for simulation, containers in runs.items():
        for level, container in containers.items():
            directory, prefix = level_path(*level)
            stem = out / directory / f"{prefix}sim-{simulation}"
            written.append(_copy(container, stem.with_name(f"{stem.name}_result.h5")))
            written.append(
                _write_json(
                    stem.with_name(f"{stem.name}_result.json"), _array_descriptions(container, natives[simulation][level])
                )
            )
    if code:
        written += _write_code(code, out, natives)
    written += _write_dynamics(out, natives)
    written += _write_networks(source, out, natives, connectome)
    for simulation, records in natives.items():
        leaves = {level: dict(_leaves(record)) for level, record in records.items()}
        first, *others = leaves.values()
        shared = {path: value for path, value in first.items() if all(path in own and own[path] == value for own in others)}
        name = f"sim-{simulation}_experiment.json"
        written.append(_write_json(out / "spec" / name, _nested(shared)))
        for level, own in leaves.items():
            directory, prefix = level_path(*level)
            differing = {path: value for path, value in own.items() if path not in shared}
            if differing:
                written.append(_write_json(out / directory / "spec" / f"{prefix}{name}", _nested(differing)))
    return written


def _label(text) -> str:
    """The `desc-` label that `text`, the name of a dynamics or the label of a network, gives its file: its words in CamelCase, alphanumeric only."""
    return "".join(word[:1].upper() + word[1:] for word in re.findall(r"[0-9A-Za-z]+", str(text or "")))


def _most_common(components: list[dict]) -> dict:
    """The component that most of `components` equal, the first of them on a tie."""
    spelled = [json.dumps(component, sort_keys=True, default=str) for component in components]
    return components[max(range(len(components)), key=lambda index: (spelled.count(spelled[index]), -index))]


class _Member(NamedTuple):
    """One experiment's dynamics or network at one subject and session, and what a description it shares has to state as it does."""

    simulation: str
    level: tuple[str | None, str | None]
    record: dict
    component: dict
    held: str


def _states_over(component: dict, stated: dict) -> bool:
    """Whether `component` states every value of `stated`, so that it reads as `stated` with its own values over it."""
    return not set(dict(_leaves(stated))) - set(dict(_leaves(component)))


def _places(out: Path, suffix: str, named: dict[str, list[_Member]]) -> dict[Path, tuple[dict, list[_Member]]]:
    """Where each description of `named`, its members under the name of their file, goes, what it states, and the members that name it.

    The file `spec/<name>_<suffix>.json` states the component most members state, and its members are those that hold what it holds (`_Member.held`) and state every value it does. Any other member gets a description of its own: `spec/sim-<id>_<suffix>.json` where all members of its experiment are such and state one component, else one in the `spec/` of each subject or session.
    """
    places: dict[Path, tuple[dict, list[_Member]]] = {}
    for name, group in named.items():
        common = _most_common([member.component for member in group])
        held = next(member.held for member in group if member.component == common)
        sharing = [member for member in group if member.held == held and _states_over(member.component, common)]
        places[out / "spec" / f"{name}_{suffix}.json"] = (common, sharing)
        rest = [member for member in group if not any(member is other for other in sharing)]
        for simulation in dict.fromkeys(member.simulation for member in rest):
            own = [member for member in rest if member.simulation == simulation]
            top = out / "spec" / f"sim-{simulation}_{suffix}.json"
            whole = len(own) == sum(member.simulation == simulation for member in group)
            if (
                whole
                and top not in places
                and len({json.dumps([m.component, m.held], sort_keys=True, default=str) for m in own}) == 1
            ):
                places[top] = (own[0].component, own)
                continue
            for member in own:
                directory, prefix = level_path(*member.level)
                places[out / directory / "spec" / f"{prefix}sim-{simulation}_{suffix}.json"] = (member.component, [member])
    return places


def _pointing(component: dict, stated: dict, uri: str) -> dict:
    """`component` as the `iri` of the description `uri` that states `stated`, with each value of `component` that differs from it."""
    own, theirs = dict(_leaves(component)), dict(_leaves(stated))
    return {"iri": uri, **_nested({path: value for path, value in own.items() if path not in theirs or theirs[path] != value})}


def _uri(out: Path, path: Path) -> str:
    return bids_uri(path.relative_to(out))


def _write_dynamics(out: Path, natives: dict[str, dict]) -> list[Path]:
    """Write the dynamics of the experiments of `natives` to `spec/desc-<name>_dynamics.json`, one for those that share it (`_places`), and make each experiment name its file by `iri` and state only its own values; return the files written. A dynamics without a name stays in its experiment."""
    named: dict[str, list[_Member]] = {}
    for simulation, records in natives.items():
        for level, record in records.items():
            dynamics = record.get("dynamics")
            if isinstance(dynamics, dict) and _label(dynamics.get("name")):
                member = _Member(simulation, level, record, dynamics, json.dumps(dynamics.get("iri")))
                named.setdefault(f"desc-{_label(dynamics['name'])}", []).append(member)
    written = []
    for path, (stated, members) in _places(out, "dynamics", named).items():
        written.append(_write_json(path, stated))
        for member in members:
            member.record["dynamics"] = _pointing(member.component, stated, _uri(out, path))
    return written


def _write_networks(source: Path, out: Path, natives: dict[str, dict], connectome: str) -> list[Path]:
    """Write the network of each experiment of `natives` to a network description, one for those that share it (`_places`), and make each experiment name its file by `iri` and state only its own values; return the files written.

    A network is named `desc-<label>` by its label, as the experiment or the file the run wrote beside the result states it, and `sim-<id>` without one. Networks share a description where they hold one connectivity: the container the run wrote (`_write_network`), the file beside it, and the nodes and edges they state (`tvbo.specify.sources.network_sidecar.CONNECTIVITY_SLOTS`), compared by their sha256.
    """
    named: dict[str, list[_Member]] = {}
    for simulation, records in natives.items():
        for level, record in records.items():
            network = record.get("network")
            if not isinstance(network, dict):
                continue
            block = {key: value for key, value in network.items() if key != "data_file"}
            native = source / network["data_file"] if network.get("data_file") else None
            beside = native.with_suffix(".yaml") if native else None
            stated = (yaml.safe_load(beside.read_text(encoding="utf-8")) or {}) if beside and beside.exists() else {}
            held = hashlib.sha256(native.read_bytes() if native and native.exists() else b"")
            connectivity = {key: value for key, value in stated.items() if key != "data_file"}
            held.update(
                json.dumps(
                    [connectivity, [block.get(key) for key in CONNECTIVITY_SLOTS]], sort_keys=True, default=str
                ).encode()
            )
            label = _label(block.get("label") or stated.get("label"))
            member = _Member(simulation, level, record, block, held.hexdigest())
            named.setdefault(f"desc-{label}" if label else f"sim-{simulation}", []).append(member)
    written = []
    for path, (common, members) in _places(out, "network", named).items():
        stated = common
        companion = members[0].record["network"].get("data_file")
        if companion:
            written += _write_network(source, companion, out, path, connectome)
            stated = deep_merge(json.loads(path.read_text(encoding="utf-8")), common)
        written.append(_write_json(path, stated))
        for member in members:
            member.record["network"] = _pointing(member.component, common, _uri(out, path))
    return list(dict.fromkeys(written))
