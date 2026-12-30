"""BIDS BEP034 Export Module.

This module provides utilities for exporting TVB simulation data to BIDS format following the BEP034 Computational Modeling Extension v1.0.0, and `read_description` reads the description of an experiment back from a dataset in the layout of the revised BEP034.

Uses:
- Pydantic models from tvbo.specify.datamodel for metadata serialization
- pybids for BIDS-compliant filename generation
- nibabel for CIFTI-2 ptseries files
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from urllib.parse import quote, unquote, urlparse
from urllib.request import url2pathname

from bids.layout.writing import build_path
from pydantic import BaseModel, ConfigDict, Field

from tvbo.specify.records import deep_merge
from tvbo.specify.sources.study_layout import study_root

# `suffix`/`extension` are value-constrained so an invalid combination fails fast; `model`, `desc` and `split` are optional. Two patterns because a result comes either from a run (`exp-`) or from a declared analysis (`ana-`), and one universal `_result` suffix names the kind of data for both — a BIDS suffix never encodes the shape of the array inside. Two extensions, because a container is `.h5` and its one metadata sidecar is the frozen `.yaml` spec that produced it.
RESULT_PATTERNS = [
    "[sub-{subject}_][ses-{session}_]exp-{experiment}[_model-{model}][_desc-{description}][_split-{split}]_{suffix<result>}{extension<.h5|.yaml>}",
    "ana-{analysis}[_desc-{description}]_{suffix<result>}{extension<.h5|.yaml>}",
]

RESULT_ENTITIES = {
    "sub": "The subject a per-subject shard ran, when a dataset fans out over a cohort. Absent for a single-network run.",
    "ses": "The session of that subject the shard ran, when the subject's data has several. Never without `sub-`.",
    "exp": "The experiment id the run came from — the `name` of one entry under the study's `experiments:`.",
    "ana": "The name of a declared analysis, in place of `exp-`. A file carries one or the other, never both.",
    "model": "The dynamics the run integrated, so the one fact a reader most wants to filter on is queryable rather than buried in `desc-`.",
    "desc": "BIDS's free-text discriminator, for two results of the same experiment that differ in nothing a named entity captures.",
    "split": "The array-task index of one shard of a sweep, zero-padded. Present only until the shards are gathered.",
}
"""What each entity in :data:`RESULT_PATTERNS` identifies.

Documented beside the patterns they parameterise, so the reference the BIDS page renders and the grammar a filename is built from cannot disagree.
"""


def entity_value(value) -> str:
    """``value`` as a legal BIDS entity value: the alphanumeric characters, in order.

    BIDS requires an entity value to be alphanumeric, because a hyphen or underscore inside one moves the key/value boundary and makes the file unqueryable. Every name tvbo puts in a filename goes through here, so a name the writer accepts is a name ``tvbo validate study`` accepts.
    """
    return "".join(c for c in str(value) if c.isalnum())


def entity_label(key: str, value) -> str:
    """The label of the entity *key* that *value* names, as a file name spells it: without the ``<key>-`` prefix a caller may have kept, its alphanumeric characters (:func:`entity_value`). ``entity_label("ses", "ses-6-month")`` is ``6month``."""
    return entity_value(str(value).removeprefix(f"{key}-"))


OWN_DATASET = "bids::"
"""The prefix of a BIDS URI that addresses a file of the same dataset by its path from the dataset root."""

BIDS_URI = re.compile(r"bids:(?P<dataset>[0-9A-Za-z]*):(?P<path>\S+)")
"""A whole string that is a BIDS URI: `bids::<path>` for a file of the dataset that states it, `bids:<dataset>:<path>` for one of a linked dataset."""


def bids_uri(path: str | Path) -> str:
    """The BIDS URI of the file at `path` from the root of the dataset that states it, a character no URI may hold percent-encoded; `bids_uri_path` reads it back."""
    return OWN_DATASET + quote(Path(path).as_posix())


def bids_uri_path(uri: str, start: str | Path) -> Path:
    """The file the BIDS URI `uri` names, read from `start`, a file or directory of the dataset that states it.

    `bids::<path>` is a path from the root of that dataset, the nearest directory at or above `start` that holds a `dataset_description.json` (`tvbo.specify.sources.study_layout.study_root`). `bids:<name>:<path>` is a path from the dataset that the `DatasetLinks` of that description give for `<name>`, as a `file:` URI or as a path from the root.

    Raises:
        ValueError: `uri` is no BIDS URI, no directory at or above `start` is a dataset, or its `DatasetLinks` have no `<name>` or give it as a URI that is not `file:`.
    """
    parsed = BIDS_URI.fullmatch(uri)
    if parsed is None:
        raise ValueError(f"{uri!r} is no BIDS URI (`bids:[<dataset>]:<path>`).")
    name, path = parsed["dataset"], unquote(parsed["path"])
    try:
        root = study_root(start)
    except FileNotFoundError:
        raise ValueError(
            f"{uri} is read from {start}, which lies in no BIDS dataset: no directory above it holds a dataset_description.json."
        ) from None
    if name:
        links = json.loads((root / "dataset_description.json").read_text(encoding="utf-8")).get("DatasetLinks") or {}
        if name not in links:
            raise ValueError(
                f"{uri} names the dataset {name!r}, which the DatasetLinks of {root / 'dataset_description.json'} do not give ({sorted(links)})."
            )
        link = urlparse(links[name])
        if link.scheme not in ("", "file"):
            raise ValueError(
                f"{uri} names the dataset {name!r}, which the DatasetLinks give as {links[name]}: only a `file:` URI or a path names files that can be read here."
            )
        root = Path(url2pathname(link.path)) if link.scheme == "file" else (root / links[name]).resolve()
    return root / path


NON_FINITE = {"Infinity": math.inf, "-Infinity": -math.inf, "NaN": math.nan}
"""How a description spells the numbers JSON has no token for, as strings."""


def map_scalars(node, scalar):
    """`node` with `scalar` applied to every value that is neither a mapping nor a list."""
    if isinstance(node, dict):
        return {key: map_scalars(value, scalar) for key, value in node.items()}
    if isinstance(node, list):
        return [map_scalars(value, scalar) for value in node]
    return scalar(node)


def level_path(subject: str | None, session: str | None) -> tuple[str, str]:
    """The directory, from the dataset root, and the name prefix of the files of one subject and session: `sub-01/ses-pre` and `sub-01_ses-pre_`, and both empty for a group-level file."""
    parts = [f"{key}-{entity_label(key, value)}" for key, value in (("sub", subject), ("ses", session)) if value]
    return "/".join(parts), "".join(f"{part}_" for part in parts)


def read_description(dataset: str | Path, simulation: str, subject: str | None = None, session: str | None = None) -> dict:
    """The description of the experiment `sim-<simulation>` in a BEP034 dataset, as one mapping (`tvbo.SimulationExperiment.from_bids` builds the experiment from it).

    The values `sub-<subject>/spec/` states replace those of the top-level `spec/`, and those `sub-<subject>/ses-<session>/spec/` states replace both; a value that is a BIDS URI (`bids::<path>`, or `bids:<name>:<path>` for a dataset its `DatasetLinks` give) becomes the absolute path of that file (`bids_uri_path`), a record that names by `iri` the description it is stated in is that description with its own values over it, read the same way, where a network description (`_network.json`) leaves its connectivity to be loaded from it as the network's `data_file` (`tvbo.specify.sources.network_sidecar.CONNECTIVITY_SLOTS`), and the name of a non-finite number (`Infinity`, `-Infinity`, `NaN`) becomes that number.

    Args:
        dataset: The root of the dataset.
        simulation: The label of the `sim-` entity.
        subject: The label of the `sub-` entity whose values are merged in, if any.
        session: The label of the `ses-` entity of that subject whose values are merged in, if any.

    Raises:
        FileNotFoundError: The dataset has no `sub-<subject>` directory, or that subject no `ses-<session>` directory.
        ValueError: A session is named without its subject.
    """
    from tvbo.specify.sources.network_sidecar import CONNECTIVITY_SLOTS

    if session and not subject:
        raise ValueError(f"the session {session!r} is one of a subject's, so name the subject too.")
    dataset = Path(dataset).resolve()
    name = f"sim-{entity_label('sim', simulation)}_experiment.json"
    description = json.loads((dataset / "spec" / name).read_text(encoding="utf-8"))
    levels = [(subject, None)] if subject else []
    if session:
        levels.append((subject, session))
    for level in levels:
        directory, prefix = level_path(*level)
        if not (dataset / directory).is_dir():
            raise FileNotFoundError(f"{dataset} has no {'session' if level[1] else 'subject'} {directory}.")
        own = dataset / directory / "spec" / f"{prefix}{name}"
        if own.exists():
            description = deep_merge(description, json.loads(own.read_text(encoding="utf-8")))

    def read(node):
        if isinstance(node, dict):
            uri = node.get("iri")
            if not (isinstance(uri, str) and BIDS_URI.fullmatch(uri)):
                return {name: read(value) for name, value in node.items()}
            own = {name: value for name, value in node.items() if name != "iri"}
            stated = json.loads(bids_uri_path(uri, dataset).read_text(encoding="utf-8"))
            if uri.endswith("_network.json"):
                stated = {name: value for name, value in stated.items() if name not in (*CONNECTIVITY_SLOTS, "data_file")}
                stated["data_file"] = uri
            return read(deep_merge(stated, own))
        if isinstance(node, list):
            return [read(value) for value in node]
        if not isinstance(node, str):
            return node
        if BIDS_URI.fullmatch(node):
            return str(bids_uri_path(node, dataset))
        return NON_FINITE.get(node, node)

    return read(description)


def declared_model(experiment) -> str | None:
    """The name of the model *experiment*'s dynamics declares, its name or label."""
    dyn = getattr(experiment, "dynamics", None)
    return (getattr(dyn, "name", None) or getattr(dyn, "label", None)) if dyn else None


def stem_model(experiment) -> str | None:
    """The model *experiment*'s result's ``model-`` entity names: the one it declared before a pin set another, none where it declared none, which :func:`tvbo.run.study.pins.apply_axis_pins` keeps as ``_declared_model`` so every cell of a whole-run exploration writes under the experiment's one stem, else the one its dynamics declares (:func:`declared_model`)."""
    return getattr(experiment, "_declared_model", declared_model(experiment))


def result_entities(experiment, extension: str = ".h5") -> dict:
    """BIDS entities for an experiment's result, with alphanumeric values.

    Every value passes through :func:`entity_value`. The model goes in its own ``model-`` entity rather than being packed into ``desc-``: ``desc-`` is BIDS's free-text discriminator, and spending it on the model made the one fact a reader most wants to filter on unqueryable. Returns a dict ready for :func:`bids.layout.writing.build_path` with :data:`RESULT_PATTERNS`.
    """
    _alnum = entity_value

    entities = {"suffix": "result", "extension": extension}
    # A per-subject shard carries its subject, and the session of that subject it ran, so the results of a cohort do not collide.
    if active_subject := getattr(experiment, "_active_subject", None):
        entities["subject"] = entity_label("sub", active_subject)
    if active_session := getattr(experiment, "_active_session", None):
        entities["session"] = entity_label("ses", active_session)
    # One array task's slice of a sweep. In the NAME, so a kit's shards sit flat in one directory and the gather globs them without walking a per-job tree.
    active_split = getattr(experiment, "_active_split", None)
    if active_split is not None:
        entities["split"] = f"{int(active_split):04d}"
    eid = getattr(experiment, "id", None)
    if eid is not None:
        entities["experiment"] = _alnum(eid)
    model = stem_model(experiment)
    if model and _alnum(model):
        entities["model"] = _alnum(model)[:24]  # keep the entity compact
    return entities


SPEC_SUFFIXES = {
    "dynamics": "Dynamics",
    "network": "Network",
    "experiment": "SimulationExperiment",
    "analysis": "Analysis",
    "figure": "Figure",
    "study": "SimulationStudy",
    "dataset": "Dataset",
    "dataref": "DataRef",
    "theme": "Theme",
    "argument": "ScientificArgument",
    "function": "Function",
    "target": "ReplicationTarget",
    "algorithm": "Algorithm",
    "parameter": "Parameter",
    "stateVariable": "StateVariable",
    "noise": "Noise",
    "coupling": "Coupling",
    "integrator": "Integrator",
    "observation": "Observation",
}
"""BIDS suffix to the tvbo class a spec fragment of that suffix declares.

Every fragment is named for the class its envelope declares, whether the recipe lists it (an experiment, an analysis, a figure) or several records share it through ``!include``, as a slot's value or merged with ``<<:`` (a dynamics, a network, a parameter, a noise). The loader drops the envelope where the fragment is spliced in, and a fragment included under a key of a keyed collection, such as a parameter under ``parameters:``, leaves out the ``name`` that key gives.

A BIDS suffix is precisely the field that names what kind of thing a file is, and a tvbo file already declares that in its ``tvbo_class`` envelope. Making the two the same turns the filename into a checkable restatement of the envelope, which is what ``tvbo validate study`` checks, and gives BEP034+ a suffix vocabulary to propose in place of ``eq``/``param``.

``_result`` is deliberately absent. A result container is data, named by :data:`RESULT_PATTERNS`, and its YAML sidecar takes the container's name per BIDS rather than its own class's — so the one file whose suffix and envelope legitimately disagree is not held to a rule it cannot keep.
"""


def analysis_entities(name, extension: str = ".h5") -> dict:
    """BIDS entities for a declared analysis's own result container.

    The analysis's name becomes the ``ana-`` entity, through :func:`entity_value` like every other entity value, so its container sits beside the experiment results it was derived from and a listing groups the two by prefix.
    """
    value = entity_value(name)
    if not value:
        raise ValueError(f"analysis name {str(name)!r} has no alphanumeric characters, so it cannot name a container.")
    return {"suffix": "result", "extension": extension, "analysis": value}


def build_result_path(experiment=None, *, entities: dict = None, extension: str = ".h5") -> str:
    """Filename for an experiment result via pybids ``build_path`` + RESULT_PATTERNS."""
    return build_path(entities or result_entities(experiment, extension=extension), RESULT_PATTERNS)


# Pydantic Models for BEP034 Metadata (Sidecars)


class BidsBaseModel(BaseModel):
    """Base model for the BIDS metadata documents tvbo writes."""

    model_config = ConfigDict(
        extra="allow",
        arbitrary_types_allowed=True,
    )

    def to_json(self, **kwargs) -> str:
        """Export to JSON string."""
        return self.model_dump_json(indent=2, exclude_none=True, **kwargs)

    def to_dict(self) -> dict:
        """Export to dictionary, excluding None values."""
        return self.model_dump(exclude_none=True)


def _record_bids_version() -> str:
    """The BIDS version the layout record was written against, imported late to avoid a cycle."""
    from tvbo.specify.sources.study_layout import load_layout

    return str(load_layout().bids_version)


class DatasetDescription(BidsBaseModel):
    """BIDS dataset_description.json model.

    ``BIDSVersion`` comes from the layout record rather than a literal, so a dataset a run writes cannot claim a different version from the one the record scaffolds a study against.
    """

    Name: str = Field(..., description="Name of the dataset")
    BIDSVersion: str = Field(default_factory=_record_bids_version, description="BIDS specification version")
    DatasetType: str = Field(default="derivative", description="Dataset type")
    GeneratedBy: list[dict] = Field(default_factory=list, description="Tools that generated this dataset")


# Utility helpers


def get_unique_entity_values(bids_layout, key) -> set:
    """Get a set of all unique values for a given entity key from the BIDSLayout files.

    Args:
        bids_layout (BIDSLayout): The BIDSLayout object to extract entities from.
        key (str): The entity key to extract values for (e.g., 'atlas', 'space').

    Returns:
        set: A set of unique values for the specified entity key.
    """
    unique_values = set()
    files = bids_layout.get(return_type="file")

    for file in files:
        entities = bids_layout.parse_file_entities(file)
        if key in entities:
            unique_values.add(entities[key])

    return unique_values
