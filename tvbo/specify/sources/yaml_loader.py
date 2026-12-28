"""YAML loader wrapper used by every ``Network.from_file`` / ``SimulationExperiment.from_file`` / ``SimulationStudy.from_file`` entry point in TVBO.

A safe loader (:data:`SAFE_LOADER`) that refuses a duplicate key and adds two generally-useful YAML idioms:

* **Merge keys** (``<<: *anchor``) — standard YAML 1.1 semantics. Lets an inline override reuse another block with one slot changed:

  .. code-block:: yaml

      kuramoto_10hz: &kuramoto_10hz
        name: Kuramoto
        parameters: {omega: 0.0628}

      kuramoto_20hz:
        <<: *kuramoto_10hz
        parameters: {omega: 0.1257}

* **`!include`** — substitute the value at a directive's position with the contents of another YAML file. Paths are resolved relative to the directory of the file containing the directive; absolute paths are accepted as-is. Anchors in the included document are scoped to that document only (each include uses a fresh loader instance), so fragments are readable in isolation.

  .. code-block:: yaml

      experiments:
        - !include _experiments/exp1.yaml
        - !include _experiments/exp2.yaml

  The two idioms **compose**: an ``!include`` may appear as the value of a merge key, so a fragment file can be merged into a mapping alongside the mapping's own entries and alongside other anchors. Without this a shared fragment could only ever *replace* a whole slot, which forces every consumer of a partial fragment (a haemodynamic cascade shared by two models) to copy it instead:

  .. code-block:: yaml

      state_variables:
        <<: !include _balloon_states.yaml
        phi: {...}

      parameters:
        <<: [*model_params, !include _balloon_parameters.yaml]

Both idioms are pure data-format machinery; they don't introduce any TVBO-specific semantics into user YAMLs. Any generated class loads through ``yaml_loader.load``.
"""

from __future__ import annotations

import io
import os
import re
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from tvbo.specify.records import deep_merge, mappings

SAFE_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
"""The loader every record is parsed with: libyaml's where PyYAML was built with it, since the one written in Python takes several times as long on the full recipes and atlases a study reads."""

_MERGE_TAG = "tag:yaml.org,2002:merge"
INCLUDE_TAG = "!include"

ENVELOPE_KEYS = ("tvbo_class", "schema_version")
"""Keys that annotate a serialized FILE's class and schema version rather than the object's slots. TVBO writes them itself — every one of the 121 network sidecars in the
database opens with ``tvbo_class: tvbo:Network`` — so its own loader has to accept them. They are dropped on every route into a class constructor — a document root, a plain
``!include``, and a fragment merged with ``<<: !include`` — and kept by :func:`load_as_dict`, whose callers dispatch on them."""

_ENVELOPE_CLASS = re.compile(r"^tvbo_class:\s*[\"']?([\w:.-]+)", re.MULTILINE)


def declared_class(source) -> str | None:
    """The class a document names in its own ``tvbo_class`` envelope, or ``None``.

    Accepts the parsed mapping or the raw YAML text, because a caller deciding WHICH class to parse as has not parsed yet — and a document that says what it is should never lose that argument to a guess about its shape. Only a root-level key counts, and the CURIE prefix is stripped, so ``tvbo:SimulationStudy`` answers ``SimulationStudy``.
    """
    if isinstance(source, dict):
        declared = source.get("tvbo_class")
    else:
        match = _ENVELOPE_CLASS.search(str(source))
        declared = match.group(1) if match else None
    return str(declared).split(":")[-1] if declared else None


def read_recorded(path: str | Path) -> Any:
    """The document tvbo wrote to *path*, such as a container's sidecar, as plain data (:data:`SAFE_LOADER`)."""
    return yaml.load(Path(path).read_text(encoding="utf-8"), Loader=SAFE_LOADER)


def declares_study(text: str) -> bool:
    """Whether the YAML *text* is a ``SimulationStudy``: its ``tvbo_class`` envelope says so, or, without one, its shape does (``experiments`` with a ``title``, ``simulation_experiments``, or ``studies``), the reading ``tvbo run`` gives a recipe."""
    declared = declared_class(text)
    return declared == "SimulationStudy" or (
        declared is None
        and ("simulation_experiments" in text or ("experiments:" in text and "title:" in text) or "studies:" in text)
    )


def _flatten_map_constructor(loader: yaml.Loader, node: yaml.MappingNode, deep: bool = False) -> dict:
    """The mapping constructor: a duplicate key is refused, and a ``<<:`` merge key is honoured.

    Standard YAML merge semantics: an explicit entry overrides any value pulled in by a ``<<:`` merge. The duplicate-key check applies to *explicit* duplicates (the same key written twice by the author) and not to keys whose collision came from a merge expansion — those are silently overridden by the explicit entry.
    """
    if not isinstance(node, yaml.MappingNode):
        from yaml.constructor import ConstructorError

        raise ConstructorError(None, None, f"expected a mapping node, but found {node.id}", node.start_mark)
    # Catch duplicate explicit keys in the user's YAML before any merge expansion runs. (Merge expansion can introduce key collisions legitimately; only explicit duplicates are an authoring error.)
    explicit_counts: dict = {}
    has_merge = False
    for key_node, _ in node.value:
        if key_node.tag == _MERGE_TAG:
            has_merge = True
            continue
        try:
            k = loader.construct_object(key_node, deep=False)
        except Exception:  # noqa: BLE001
            continue
        explicit_counts[k] = explicit_counts.get(k, 0) + 1
    for k, n in explicit_counts.items():
        if n > 1:
            raise ValueError(f'Duplicate key: "{k}"')

    if has_merge:
        _compose_include_merges(loader, node)
        loader.flatten_mapping(node)

    mapping: dict = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        value = loader.construct_object(value_node, deep=deep)
        # Later entries override earlier ones: this matches standard YAML merge-key semantics where explicit values override merged ones.
        mapping[key] = value
    return mapping


def _compose_include_merges(loader: yaml.Loader, node: yaml.MappingNode) -> None:
    """Replace ``!include`` nodes sitting under a ``<<:`` merge key with the composed file.

    ``flatten_mapping`` works on the node tree and rejects anything that is not a mapping node, so an ``!include`` — a scalar node until its constructor runs — cannot be merged.
    Composing the referenced file into a node here, before the flatten, makes the two idioms compose without touching PyYAML's merge semantics: the spliced node is an ordinary mapping and precedence (explicit over merged, earlier merge over later) stays exactly as it was.
    """
    _splice_merged_includes(node, getattr(loader, "_tvbo_base_dir", Path.cwd()))


def _splice_merged_includes(node: yaml.MappingNode, base_dir: Path) -> None:
    """Compose every ``!include`` under a merge key of *node* in place, its path read against *base_dir*."""
    for entry, (key_node, value_node) in enumerate(node.value):
        if key_node.tag != _MERGE_TAG:
            continue
        if isinstance(value_node, yaml.SequenceNode):
            value_node.value = [_compose_included(s, base_dir) if s.tag == INCLUDE_TAG else s for s in value_node.value]
        elif value_node.tag == INCLUDE_TAG:
            node.value[entry] = (key_node, _compose_included(value_node, base_dir))


def _compose_included(node: yaml.ScalarNode, base_dir: Path) -> yaml.Node:
    """The ``!include`` target composed to a node tree rather than constructed to a dict.

    Same file resolution and same anchor scoping as the ``!include`` constructor — the fragment is composed with its own loader class, so its anchors stay file-local. The file envelope (:data:`ENVELOPE_KEYS`) is dropped: it describes the fragment's file, not the object it is merged into, and would reach the parent class as an unknown slot. The fragment's own includes are settled against its directory before it is spliced (:func:`_settle_nested_includes`).
    """
    if not isinstance(node, yaml.ScalarNode):
        raise yaml.constructor.ConstructorError(None, None, "!include expects a scalar (a file path)", node.start_mark)
    path = include_path(str(node.value), base_dir)
    with open(path) as fh:
        composed = yaml.compose(fh, _make_loader_class(path.parent))
    if not isinstance(composed, yaml.MappingNode):
        raise yaml.constructor.ConstructorError(
            None,
            None,
            f"a merged !include must hold a mapping, but {path} holds {composed.id}",
            node.start_mark,
        )
    composed.value = [(k, v) for k, v in composed.value if not (isinstance(k, yaml.ScalarNode) and k.value in ENVELOPE_KEYS)]
    _settle_nested_includes(composed, path.parent, set())
    return composed


def _settle_nested_includes(node: yaml.Node, base_dir: Path, seen: set) -> None:
    """Resolve the ``!include`` directives inside a composed fragment against the fragment's own directory.

    A composed fragment is spliced into its parent's node tree and constructed by the parent's loader, whose base directory is the parent's. So a fragment's merged includes are composed here, and its plain ones are rewritten to the absolute path they name: a path written in a fragment then means the same file whether the fragment is read alone, included, or merged. *seen* holds the nodes already walked, since an alias is the anchored node itself.
    """
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, yaml.ScalarNode):
        if node.tag == INCLUDE_TAG:
            node.value = str(include_path(str(node.value), base_dir))
        return
    if isinstance(node, yaml.MappingNode):
        _splice_merged_includes(node, base_dir)
        for key_node, value_node in node.value:
            _settle_nested_includes(key_node, base_dir, seen)
            _settle_nested_includes(value_node, base_dir, seen)
        return
    for child in getattr(node, "value", None) or []:
        _settle_nested_includes(child, base_dir, seen)


class IncludedMapping(dict):
    """A mapping spliced in by ``!include``, remembering the file it came from.

    A fragment's relative paths mean what they say *in the fragment*: a figure record naming ``code_modules`` and a captured page states them relative to the study it belongs to, and that must not change because a second spec includes it. A plain dict loses that the moment it is spliced, so the whole fragment silently re-resolves against whoever included it. This is a dict in every other respect, so nothing downstream needs to know it exists.

    ``include_origin`` is the directory, which is what a relative path inside the fragment resolves against; ``include_source`` is the file itself, which a spliced-in object needs when it is a specification in its own right — a nested ``SimulationStudy`` records it as its ``_source_file`` and so keeps its own results root and code directory.
    """

    def __init__(self, mapping, source: Path):
        super().__init__(mapping)
        self.include_source = Path(source)
        self.include_origin = Path(source).parent


for _dumper in (yaml.Dumper, yaml.SafeDumper):
    # A dict subclass has no representer of its own; without this an included fragment cannot be dumped back out as the mapping it is.
    _dumper.add_representer(IncludedMapping, lambda dumper, data: dumper.represent_dict(data))


def include_origin(value: Any) -> Path | None:
    """The directory an ``!include``d value came from, or None for anything loaded in place."""
    return getattr(value, "include_origin", None)


def include_source(value: Any) -> Path | None:
    """The file an ``!include``d value came from, or None for anything loaded in place."""
    return getattr(value, "include_source", None)


def include_path(rel: str, base_dir: Path) -> Path:
    """An ``!include`` target resolved against the including file's directory."""
    path = Path(rel)
    if not path.is_absolute():
        path = base_dir / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"!include target not found: {path}")
    return path


def _make_include_constructor(base_dir: Path):
    """Build a ``!include`` constructor anchored at ``base_dir``.

    The included document's own file envelope (:data:`ENVELOPE_KEYS`) is dropped, as it is for a merged include: the value is spliced into a parent slot, where those keys belong to no class. A file read for its own sake keeps them — see :func:`load_as_dict`.
    """

    def _include(loader: yaml.Loader, node: yaml.Node) -> Any:
        if isinstance(node, yaml.ScalarNode):
            rel = loader.construct_scalar(node)
        else:
            raise yaml.constructor.ConstructorError(None, None, "!include expects a scalar (a file path)", node.start_mark)
        path = include_path(rel, base_dir)
        # Fresh loader instance for the included document so anchors are file-local (no name capture from or into the parent document).
        with open(path) as fh:
            value = strip_envelope(yaml.load(fh, _make_loader_class(path.parent)))
        return IncludedMapping(value, path) if isinstance(value, dict) else value

    return _include


def _make_loader_class(base_dir: Path) -> type[yaml.SafeLoader]:
    """Build a fresh loader subclass bound to ``base_dir``.

    A new class per base directory is the simplest way to thread the directory context through PyYAML's class-level constructor registry without leaking state across concurrent loads.
    """

    class _TVBOLoader(SAFE_LOADER):
        _tvbo_base_dir = base_dir

    _TVBOLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _flatten_map_constructor)
    _TVBOLoader.add_constructor(INCLUDE_TAG, _make_include_constructor(base_dir))
    return _TVBOLoader


def looks_like_path(source: Any) -> bool:
    """Whether *source* names an existing file or directory rather than being the document text itself.

    A path object always counts; a string counts when it is short, has no newline and exists. Checking the shape before the filesystem avoids ``OSError: File name too long`` when a caller passes a whole document as a string.
    """
    if isinstance(source, os.PathLike):
        return True
    if not isinstance(source, str):
        return False
    if "\n" in source:
        return False
    if len(source) > 4096:
        return False
    try:
        return Path(source).exists()
    except OSError:
        return False


_EDGE_VAR_ALIASES = {"source_variable": "source_var", "target_variable": "target_var"}
"""Edge var-slot aliases, folded ONLY under an ``edges`` / ``edge_template`` key.

They must never join the global, context-free ``_SLOT_ALIASES``: ``target_variable`` is
also the *canonical* slot on stimulus events, so a context-free rename would silently
retarget every stimulus. The key-scoped application is what keeps the two apart.
"""


def resolve_edge_var_aliases(edges: Any) -> None:
    """Fold the ``source_variable`` / ``target_variable`` slot aliases onto the canonical ``source_var`` / ``target_var`` on inline edge dicts, in place.

    ``edges`` may be a single edge dict, a list of them, or ``None``; non-dict entries are left untouched.
    """
    if edges is None:
        return
    for edge in edges if isinstance(edges, (list, tuple)) else [edges]:
        if not isinstance(edge, dict):
            continue
        for alias, canonical in _EDGE_VAR_ALIASES.items():
            if alias not in edge:
                continue
            if canonical in edge:
                warnings.warn(
                    f"Edge has both '{alias}' and its canonical alias target '{canonical}'; ignoring '{alias}'.",
                    stacklevel=2,
                )
                edge.pop(alias)
            else:
                edge[canonical] = edge.pop(alias)


def lift_one_distribution(obj: dict) -> None:
    """Complete every terse ``*distribution`` mapping written directly on *obj*, in place.

    A ``Distribution`` carries its support under ``domain``; a bare ``lo``/``hi``/``step`` on any ``*distribution`` slot is lifted into ``domain``, and the distribution ``name`` is materialised as ``Uniform`` so the lifted form is a complete, valid ``{name: Uniform, domain: {lo, hi}}``. Any other keys (seed, axis, …) are preserved; a value that already states a ``domain`` is left untouched.

    One level, so the dialect can apply it to each object as it is constructed; :func:`_apply_dict_shorthands` walks a whole document with it.
    """
    for key, value in list(obj.items()):
        if (
            isinstance(key, str)
            and key.endswith("distribution")
            and isinstance(value, dict)
            and "domain" not in value
            and any(b in value for b in ("lo", "hi", "step"))
        ):
            bounds = {b: value[b] for b in ("lo", "hi", "step") if b in value}
            lifted = {k: v for k, v in value.items() if k not in ("lo", "hi", "step")}
            lifted["domain"] = bounds
            lifted.setdefault("name", "Uniform")
            obj[key] = lifted


_SCALAR_WITH_UNIT = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s+(\S.*)$")


def _split_one_scalar_unit(obj: dict) -> None:
    """Split a ``value:`` written as one quantity — ``value: 3.25 mV`` — into the number and the unit that are separate slots, in place.

    A quantity carries its magnitude and its unit in two slots, and writing it as a single string keeps neither: the number arrives as text, so nothing downstream can compute with it and the dimensional check has no unit to check. Reading the shorthand here means the terse form a person writes and the explicit form the schema stores are the same document.

    The split is taken only where the tail names a unit the vocabulary already knows and no ``unit`` is declared beside it, so a value whose tail is not a curated unit stays the string it was written as rather than being read as a unit nobody curated, and a declared unit is never overridden by one hidden inside the value.
    """
    value = obj.get("value")
    if not isinstance(value, str) or obj.get("unit") is not None:
        return
    match = _SCALAR_WITH_UNIT.match(value.strip())
    if not match:
        return
    from tvbo.specify.units.names import normalize_unit

    unit = normalize_unit(match.group(2))
    if not unit:
        return
    number = match.group(1)
    obj["value"] = float(number) if {".", "e", "E"} & set(number) else int(number)
    obj["unit"] = unit


def _lift_one_legend(obj: dict) -> None:
    """Expand a terse ``legend`` written directly on *obj* into the object the schema stores, in place.

    A panel's key is a `Legend`: whether it is drawn, where it sits, whether it is boxed, how many columns it runs to. Most panels want only the corner, so ``legend: upper right``, ``legend: true`` and ``legend: false`` stay writable and mean ``{loc: upper right}``, ``{show: true}`` and ``{show: false}``. Reading them here means the terse form a person writes and the object the datamodel holds are the same document, and a panel that later needs two columns keeps the word it had.
    """
    value = obj.get("legend")
    if isinstance(value, str):
        obj["legend"] = {"loc": value}
    elif isinstance(value, bool):
        obj["legend"] = {"show": value}


def _apply_dict_shorthands(obj: Any) -> Any:
    """Apply every one-level dict convenience at every depth of *obj*: the edge var-slot aliases on its ``edges`` / ``edge_template``, the legacy domain slots of its ``state_variables``, :func:`lift_one_distribution` and :func:`_lift_one_legend` on the way down, :func:`_split_one_scalar_unit` on the way back up.

    One walk rather than one per convenience, so a document is traversed once however many of them there are. A parent folds its children before the walk reaches them, so the terse ``distribution`` a state variable's ``boundaries`` fold leaves behind is completed when the walk lifts that state variable. The edge and state-variable folds key on the slot name rather than on the enclosing class, so they apply wherever a network or a model sits in the document. In place, because an ``!include``d fragment is a dict SUBCLASS carrying the file it came from, and rebuilding it as a plain dict is how that origin gets lost.
    """
    if isinstance(obj, dict):
        for key in ("edges", "edge_template"):
            resolve_edge_var_aliases(obj.get(key))
        for sv in _state_variable_dicts(obj.get("state_variables")):
            fold_one_state_variable_domain(sv)
        lift_one_distribution(obj)
        _lift_one_legend(obj)
        for value in obj.values():
            _apply_dict_shorthands(value)
        _split_one_scalar_unit(obj)
    elif isinstance(obj, list):
        for item in obj:
            _apply_dict_shorthands(item)
    return obj


def fold_one_state_variable_domain(sv: dict) -> None:
    """Fold a single state variable's legacy domain slots in place.

    * ``range`` (a ``domain`` alias) → ``domain`` when no explicit ``domain`` is set.
    * ``boundaries`` (deprecated hard-clamp slot) → ``domain`` with ``enforce: clamp``; a co-existing descriptive ``domain`` is preserved as the sampling ``distribution`` (a terse ``{lo, hi}`` that the distribution-lift then completes) so a half-open clamp cannot drop a finite IC-sampling range.

    The schema declares ``range``/``boundaries`` as ``domain`` aliases, but LinkML aliases are metadata only (the loader keys on the canonical slot), so the fold runs on the dict before LinkML sees it: on every state variable of a loaded document (:func:`_apply_dict_shorthands`) and on each state variable the Python construction path builds (``tvbo.specify.datamodel.dialect``), so ``yaml_loader.load``/``loads`` matches ``Dynamics.from_file`` for legacy files.

    A ``Range`` object or an ``(lo, hi[, step])`` sequence is accepted as well as a mapping: the class carries no ``boundaries`` slot, so a value this cannot read would be popped and lost without a word.
    """
    if "range" in sv:
        if sv.get("domain") is None:
            sv["domain"] = sv.pop("range")
        else:
            warnings.warn(
                "State variable has both 'range' and its canonical alias 'domain'; ignoring 'range'.",
                stacklevel=2,
            )
            sv.pop("range")
    if sv.get("boundaries") is not None:
        bnd = _as_bounds_mapping(sv.pop("boundaries"))
        bnd.setdefault("enforce", "clamp")
        prev = sv.get("domain")
        if isinstance(prev, dict) and sv.get("distribution") is None:
            sv["distribution"] = {k: prev[k] for k in ("lo", "hi", "step") if k in prev}
        sv["domain"] = bnd


def _as_bounds_mapping(bounds: Any) -> dict:
    """*bounds* as a plain ``{lo, hi[, step, enforce]}`` mapping.

    Accepts the mapping the YAML path always hands over, the ``(lo, hi[, step])`` sequence and the ``Range`` object the Python construction path may, and raises on anything else rather than dropping a hard clamp silently. Only the bounds are read off an object — ``boundaries`` means clamp, so the caller supplies ``enforce``.
    """
    bound_keys = ("lo", "hi", "step")
    if isinstance(bounds, dict):
        return dict(bounds)
    if isinstance(bounds, (list, tuple)) and 2 <= len(bounds) <= 3:
        return dict(zip(bound_keys, bounds, strict=False))
    read = {k: getattr(bounds, k, None) for k in bound_keys}
    if read["lo"] is None and read["hi"] is None:
        raise ValueError(
            "State variable 'boundaries' must state lo/hi as a mapping, a (lo, hi[, step]) "
            f"sequence or a Range; got {bounds!r}."
        )
    return {k: v for k, v in read.items() if v is not None}


def _state_variable_dicts(svs: Any) -> list:
    """The mapping members of a ``state_variables`` value, keyed or listed; anything else holds none."""
    members = svs.values() if isinstance(svs, dict) else svs if isinstance(svs, list) else []
    return [sv for sv in members if isinstance(sv, dict)]


_PATH_KEYS = ("bids_dir", "mesh_file", "data_file", "code_source", "path", "file")


def anchor_paths(obj: Any, origin: Path) -> Any:
    """Rewrite a spliced fragment's relative file references to absolute, against the directory it came from.

    A document moved out of its own directory takes its relative paths with it, and they then resolve against whoever spliced it — which is how an experiment lifted from the database comes to look for its connectome under the including study. Anchoring is guarded by existence: a value is rewritten only when it actually names something at the origin, so a path-shaped string that is not a path is left alone.
    """
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in _PATH_KEYS and isinstance(value, str) and not Path(value).is_absolute():
                candidate = (origin / value).resolve()
                if candidate.exists():
                    obj[key] = str(candidate)
                    continue
            anchor_paths(value, origin)
    elif isinstance(obj, list):
        for item in obj:
            anchor_paths(item, origin)
    return obj


def _expand_curated_experiments(data: Any) -> Any:
    """Replace a study's curated-experiment IRI references with the documents they name.

    ``experiments: [tvbo:experiments/<name>]`` loads that experiment out of the database in place, with its relative paths anchored at the database directory it came from. A path reference cannot do this job: ``!include`` splices a document without rebasing the paths inside it, so an experiment included out of the database resolves its own ``network.bids_dir`` against the including study and loads the wrong root. The IRI carries no path of its own, so the database resolves it against the database.

    An entry may also be a mapping carrying ``iri:`` plus its own keys, which are merged over the curated document: a variant of a curated experiment — the same model run without its settle, or with one parameter moved — is then declared as the difference from it rather than as a second copy that can drift. Merging is recursive over mappings, and a null drops the curated key outright (``optimizations: null`` for a variant that only simulates).

    Only a top-level ``experiments`` list is expanded. A reference that stays a reference (``model: JansenRit1995``) is left alone, so this cannot turn a pointer into an inlined copy.
    """
    if not isinstance(data, dict):
        return data
    entries = data.get("experiments")
    if not isinstance(entries, list):
        return data

    def _ref(entry):
        """The curated IRI an entry names, or None when it is an ordinary inline experiment."""
        if isinstance(entry, str):
            return entry
        if isinstance(entry, dict) and isinstance(entry.get("iri"), str):
            return entry["iri"]
        return None

    from tvbo.explore.database import iri_target

    if not any(iri_target(_ref(e) or "") for e in entries):
        return data

    expanded = []
    for entry in entries:
        iri = _ref(entry)
        if iri is None or iri_target(iri) is None:
            expanded.append(entry)
            continue
        curated = _load_curated(iri)
        if isinstance(entry, dict):
            curated = deep_merge(curated, {k: v for k, v in entry.items() if k != "iri"}, drop_null=True)
        expanded.append(curated)
    data["experiments"] = expanded
    return data


def _load_curated(iri: str) -> dict:
    """The curated document an IRI names, envelope dropped and its relative paths anchored at the database directory it came from.

    Shared by every curated-reference expansion. Anchoring is the half that is easy to forget and impossible to notice: a document spliced out of the database takes its relative ``data_file``/``path`` references with it, and they then resolve against whoever spliced it.
    """
    from tvbo.explore.database import resolve_iri

    source = resolve_iri(iri)
    return anchor_paths(strip_envelope(load_as_dict(str(source))), source.parent)


def _expand_pipeline_references(data: Any) -> Any:
    """Splice the steps of the curated observation a ``pipeline`` entry names by ``iri``.

    A pipeline step that carries ``iri: tvbo:observation_models/<name>`` is that observation's pipeline, written once and reused: the BOLD variants differ only in their hemodynamic kernel, and repeating the interim average, the convolution and the output stride in each is how five copies of one pipeline come to drift apart. The entry's own keys are merged over the referenced step, so a reuse states only what differs from it, and a null drops a curated key outright.

    Splicing rather than gap-filling because the target is a list: an observation whose pipeline is several steps contributes all of them, in order. Overriding keys is therefore only meaningful against a single step, and naming a multi-step observation while also overriding raises rather than guessing which step the override was meant for.

    Only the steps travel. A referenced observation's own ``period``, ``parameters`` and ``data_source`` stay behind, so the spliced steps resolve those against the host — which is what a monitor reused on another grid wants, and which is also why a reference to an observation whose steps depend on its own declarations does not carry them along.

    Applies to every ``pipeline`` list in the document, at any depth, so an observation curated in the database and one written inline in a recipe expand alike. The spliced steps are copies: handing a caller the objects the curated document was parsed into lets a later mutation reach every other recipe that named it.
    """
    import copy

    from tvbo.explore.database import iri_target

    def _intact(walked, original) -> bool:
        """Whether the walk handed back the very objects it was given, a rebuilt list of unchanged members included."""
        if walked is original:
            return True
        if isinstance(walked, list) and isinstance(original, list) and len(walked) == len(original):
            return all(a is b for a, b in zip(walked, original, strict=True))
        return False

    def _walk(node):
        """*node* with every ``pipeline`` list under it expanded, or *node* itself where nothing under it names a curated step.

        Returned unchanged rather than rebuilt, because this runs on every document the loader reads and almost none of them carry a reference: copying each one a second time on top of the deepcopy :func:`_normalize_loaded` already took buys nothing.
        """
        if isinstance(node, list):
            walked = [_walk(item) for item in node]
            return node if _intact(walked, node) else walked
        if not isinstance(node, dict):
            return node
        out = {}
        for key, value in node.items():
            if key == "pipeline" and isinstance(value, list):
                out[key] = [step for entry in value for step in _steps_for(entry)]
            else:
                out[key] = _walk(value)
        return node if all(_intact(out[key], value) for key, value in node.items()) else out

    def _steps_for(entry):
        """The steps one pipeline entry contributes: itself, or the curated pipeline it names by ``iri``."""
        target = iri_target(entry.get("iri", "")) if isinstance(entry, dict) else None
        if target is None or target[0] != "Observation":
            return [_walk(entry)]
        referenced = _load_curated(entry["iri"]).get("pipeline") or []
        overrides = {k: v for k, v in entry.items() if k != "iri"}
        if not referenced:
            raise ValueError(
                f"pipeline step names {entry['iri']!r}, which declares no pipeline of its own — there is "
                "nothing to splice. Reference an observation that carries the steps you meant to reuse."
            )
        if len(referenced) != 1 and overrides:
            raise ValueError(
                f"pipeline step names {entry['iri']!r}, whose pipeline has {len(referenced)} steps, "
                f"and also overrides {sorted(overrides)} — an override has no single step to apply to. "
                "Reference it without overrides, or name a single-step observation."
            )
        return [deep_merge(step, overrides, drop_null=True) if overrides else copy.deepcopy(step) for step in referenced]

    return _walk(data)


REFERENCE_SLOTS = ("used", "label_used", "tail_used", "title_used", "labels", "values")
"""The slots a document writes a ``DataRef`` under, every one the schema declares."""


def _is_run_reference(slot: str, value: Any) -> bool:
    """Whether *value*, written under *slot*, is a reference to an experiment's result. ``labels`` and ``values`` also hold other mappings, such as the labels of a stack's entry (``labels: {experiment: decay}``), so there the mapping has to name an ``output`` too."""
    if slot not in REFERENCE_SLOTS or not isinstance(value, dict) or not isinstance(value.get("experiment"), (str, int)):
        return False
    return slot.endswith("used") or "output" in value


def _name_experiments_by_id(data: Any) -> Any:
    """Write each reference of a study to one of its experiments by that experiment's id, in place, so a result is found under the number its container carries whichever name the recipe uses.

    ``used: {experiment: decay}`` names the experiment labelled ``decay`` as the study's plan matches it (:func:`tvbo.specify.elaboration.references.experiment_owner`), and the document is the one place that holds both the reference and the experiments: a reader of results, or an analysis in a workflow kit, has the reference alone. A reference that already spells the id (``3``, ``exp-3``) stays as written, and so does a number no experiment has, whose result may come from elsewhere, also where a label ends on that number (``fig/3``). Each study under ``studies`` names its own experiments, and is copied first, since a YAML anchor makes two studies share one reference that each reads as its own experiment. A document without ``experiments`` is left as it is.

    Raises:
        ValueError: A name matches no experiment of the study, several, or one that states no ``id``.
    """
    import copy

    if not isinstance(data, dict):
        return data
    if isinstance(data.get("studies"), list):
        data["studies"] = [_name_experiments_by_id(copy.deepcopy(nested)) for nested in data["studies"]]
    entries = [e for e in data.get("experiments") or [] if isinstance(e, dict)]
    if not entries:
        return data

    from tvbo.specify.sources.references import experiment_id

    records = [SimpleNamespace(id=e.get("id"), label=e.get("label")) for e in entries]
    labels = {str(r.label) for r in records if r.label is not None}

    def _id_of(name):
        if experiment_id(name) is not None and str(name) not in labels:
            return name
        from tvbo.specify.elaboration.references import experiment_owner

        index = experiment_owner(records)(name)
        if index is None:
            raise ValueError(
                f"A `used:` reference reads experiment {name!r}, which the study does not declare; it declares {[f'{r.id} ({r.label})' if r.label else str(r.id) for r in records]}."
            )
        own = records[index].id
        if own is None:
            raise ValueError(
                f"A `used:` reference reads experiment {name!r}, which states no `id`, so its result has no fixed number to be found under; give the experiment an `id`."
            )
        return name if experiment_id(name) == str(own) else own

    for _, node in mappings({slot: value for slot, value in data.items() if slot != "studies"}):
        for slot, value in node.items():
            if _is_run_reference(slot, value):
                value["experiment"] = _id_of(value["experiment"])
    return data


def _normalize_loaded(data: Any) -> Any:
    """Apply the dict-level TVBO conveniences shared by every load path.

    Slot aliases are folded at construction by the generated datamodel (:mod:`tvbo.specify.datamodel.dialect`), so this handles only what a class cannot: the edge-template ``source_variable``/``target_variable`` snapshot, the legacy state-variable ``boundaries``/``range`` into ``domain`` (+ ``enforce: clamp`` for boundaries), lifts the terse ``distribution: {lo, hi}`` shortcut into ``distribution: {domain: {lo, hi}}``, splits a ``value`` written as one quantity (``3.25 mV``) into the number and unit slots, loads a study's curated-experiment IRI references from the database, splices the curated observation a pipeline step names by ``iri``, and writes a reference to one of a study's experiments by that experiment's id. Both the string path (``load``/``loads``) and the dict path (``load_as_dict`` → ``Dynamics.from_file``/``from_db``) route through here so the two cannot diverge. Order matters: the boundaries fold can create a terse ``distribution`` that the following lift then completes, and the experiments are expanded first so the folds reach inside them.
    """
    import copy

    # Some passes below mutate in place; never reach through to the caller's object.
    data = copy.deepcopy(data)
    data = _expand_curated_experiments(data)
    data = _expand_pipeline_references(data)
    return _name_experiments_by_id(_apply_dict_shorthands(data))


def strip_envelope(data: Any) -> Any:
    """Drop :data:`ENVELOPE_KEYS` from a document root bound for a class constructor.

    A file may name its own class and schema version (``tvbo_class: tvbo:SimulationStudy``) so tooling can dispatch on it without being told. Those keys are slots of no class, so they must not survive into the target's ``__init__``.
    """
    if isinstance(data, dict):
        return {k: v for k, v in data.items() if k not in ENVELOPE_KEYS}
    if isinstance(data, list):
        return [strip_envelope(d) for d in data]
    return data


def _parse(source: Any, base_dir: Path) -> Any:
    """*source* — a path, a YAML string, an open stream, or data already in hand — parsed with the TVBO loader and normalised.

    Anchors, merge keys and ``!include`` are resolved against *base_dir*, and :func:`_normalize_loaded` applies the dict-level conveniences. The one parse every entry point shares, so none of them reads a document a second time.
    """
    LoaderCls = _make_loader_class(base_dir)
    if looks_like_path(source):
        with open(source) as fh:
            data = yaml.load(fh, LoaderCls)
    elif isinstance(source, str):
        data = yaml.load(io.StringIO(source), LoaderCls)
    elif hasattr(source, "read"):
        data = yaml.load(source, LoaderCls)
    else:
        data = source
    return _normalize_loaded(data)


def construct(data: Any, target_class: type, **kwargs: Any) -> Any:
    """Build *target_class* from a document :func:`load_as_dict` already parsed and normalised.

    The file envelope (:data:`ENVELOPE_KEYS`) is dropped, since it belongs to no class, and the mapping is validated as written: the record reads as the document states it until a loader settles it. Nothing is parsed again, so every mapping reaches the class in the order its author declared it.
    """
    from tvbo.specify.sources.origin import as_written

    with as_written():
        return target_class.model_validate(strip_envelope(data))


def load(source: Any, target_class: type, **kwargs: Any) -> Any:
    """*target_class* built from *source*: a path, a YAML string or an open stream.

    Expands the TVBO YAML extensions (``<<:`` merge keys, ``!include``) before validating. Relative ``!include`` paths are resolved against the directory of ``source`` when ``source`` is a path; otherwise against the current working directory.
    """
    return construct(_parse(source, _base_dir_for(source)), target_class, **kwargs)


def loads(source: str, target_class: type, **kwargs: Any) -> Any:
    """*target_class* built from the YAML text *source*; ``base_dir`` anchors relative ``!include`` paths, the current working directory when omitted."""
    base_dir = Path(kwargs.pop("base_dir", Path.cwd())).resolve()
    return construct(_parse(source, base_dir), target_class, **kwargs)


def load_as_dict(source: Any, **kwargs: Any) -> dict:
    """*source* parsed and normalised, not yet built.

    Returns a plain Python ``dict`` (or ``list`` of dicts) after applying the TVBO YAML extensions, normalised exactly as :func:`load` normalises before constructing, so the two cannot diverge. The file envelope survives, for a caller that dispatches on it. Useful for callers that need to inspect or mutate the parsed structure before handing it to :func:`construct`.
    """
    return _parse(source, _base_dir_for(source))


def _base_dir_for(source: Any) -> Path:
    if looks_like_path(source):
        return Path(str(source)).resolve().parent
    if hasattr(source, "name"):
        try:
            return Path(source.name).resolve().parent
        except (TypeError, ValueError):
            pass
    return Path.cwd()


def resolve_dynamics_aliases(d: dict) -> dict:
    """Normalize a Dynamics kwargs/metadata dict the way every load path does.

    This is ``yaml_loader._normalize_loaded``, the normalisation ``load_as_dict`` already applies to what ``from_file`` and ``from_string`` read, offered to the network/experiment coercion helpers, which may hold a dict no loader has seen; so every route applies identical conveniences and none can drift.

    It applies only what a class cannot: the legacy ``boundaries``/``range`` → ``domain`` fold (``boundaries`` gaining ``enforce: clamp``; a co-existing descriptive ``domain`` preserved as the IC-sampling ``distribution``), and the terse ``distribution: {lo, hi}`` lift. A bare ``domain`` is left untouched (``enforce`` defaults to ``none``), so clamping stays opt-in. Declared slot aliases — ``righthandside`` → ``rhs`` among them — are folded by the dialect at construction, at every nesting level, from the schema's own ``aliases:``.

    ``_normalize_loaded`` rebuilds mappings, so the normalized content is written back into ``d`` in place (``clear`` + ``update``) to honour the in-place contract the coercion callers rely on; ``d`` is also returned for convenience.
    """
    normalized = _normalize_loaded(d)
    if normalized is not d:
        d.clear()
        d.update(normalized)
    return d
