"""What a run actually did, recorded beside the container it produced.

The frozen spec beside a container says what was *asked for*. This says what *happened*: the command, when it ran, on which machine, with which package versions, and the checksum of what came out. None of that exists anywhere in a recipe, which is why it is recorded at all.

It goes into the container's own YAML sidecar, under the shared ``provenance`` slot, because that file already carries the other half of the story — the recipe, and the ``used:`` edges saying what this result was derived from. BEP028 spreads the same content over four files per container (``prov-<label>_{act,ent,env,soft}``) in a parallel ``prov/`` tree; one ``Provenance`` on the sidecar says it once, in the file a reader already has open, and cannot fall out of step with the spec it describes. ``activities`` is the run, ``environment`` the machine and the resolved package set, ``digest`` the artifact's checksum.

The sidecar is a product of the run, so these machine-specific facts are written unconditionally and never tracked — no flag decides whether a run remembers what it did.
"""

from __future__ import annotations

import hashlib
import os
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from tvbo import datamodel as datamodel

RUN_AUTHORED = (
    "date_created",
    "generated_by",
    "outputs",
    "digest",
    "root",
    "experiment_yaml_hash",
    "activities",
    "environment",
)
"""The slots a run speaks for, cleared before its record is merged into whatever the sidecar already said. A digest is a claim about bytes: a re-run that wrote no container must leave none rather than inherit the one that last matched."""

_DIGEST = "sha256"


def now() -> str:
    """The current instant as ISO 8601 with an explicit offset, which PROV requires."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def prov_label(produced_by: str) -> str:
    """The ``prov-<label>`` grouping key for the producer named by ``produced_by``.

    Built from the producer's own IRI scope, so a record set and the ``DataRef`` that reaches the same container agree on which thing produced it. ``tvbo:exp/<study>/exp-3`` gives ``exp3``; ``tvbo:ana/<study>/fcGradient`` gives ``anafcGradient``.
    """
    from tvbo.adapters.bids import entity_value
    from tvbo.data.dataref import iri_scope

    kind, _study, name = iri_scope(produced_by)
    if kind is None:
        return entity_value(produced_by) or "run"
    return entity_value(name) if kind == "exp" else f"{kind}{entity_value(name)}"


def digest_of(path: Path) -> datamodel.Digest | None:
    """The container's own checksum, or ``None`` when it is not there to read."""
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.new(_DIGEST)
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return datamodel.Digest(algorithm=_DIGEST, value=h.hexdigest())


def _dump_digest(experiment) -> str:
    """The digest of all that *experiment* states, over its normalised dump."""
    from tvbo.data.experiment_result_io import hash_yaml

    return hash_yaml(experiment.model_dump(mode="json", exclude_none=True))


def experiment_digest(experiment) -> str:
    """The digest of *experiment* as it stands, over what a result states of it (:func:`tvbo.data.cohort.publishable_experiment`): what ``experiment_yaml_hash`` records for a run. No run computes from a detail of a person, and a digest that covered one would let it be found by trying values."""
    from tvbo.data.cohort import publishable_experiment

    return _dump_digest(publishable_experiment(experiment))


def digests_of_a_run(experiment) -> set[str]:
    """The digests by which a run's record says that it ran *experiment*: its :func:`experiment_digest`, and the one that covers the details of its subjects too, which records of tvbo 0.11.0 to 0.11.3 hold."""
    return {experiment_digest(experiment), _dump_digest(experiment)}


def _requirements(declared=()) -> list[datamodel.SoftwareRequirement]:
    """The versions this run actually imported, read from the interpreter rather than from a lockfile.

    A pinned requirement is what was asked for; what ran is the version the loaded module states, and what ``importlib.metadata`` reports for a package that is not loaded or states none, since the metadata of an editable install keeps the version it was installed at. That is the claim a provenance record has to be able to make. The packages the study declares (its ``environment`` and those of its analyses and experiments) are recorded alongside the framework's, so every package the study declared it needs can be compared against the one that was installed. AUTO-07p is a source tree and no Python distribution, so a run that loaded it records the commit of that tree (:func:`auto_revision`).
    """
    from importlib.metadata import PackageNotFoundError, version

    found = []
    for name in dict.fromkeys(("tvbo", "tvboptim", "jax", "numpy", "xarray", *declared)):
        try:
            stated = getattr(sys.modules.get(name), "__version__", None) or version(name)
        except PackageNotFoundError:
            continue
        found.append(datamodel.SoftwareRequirement(name=name, version=str(stated)))
    if "auto" in sys.modules and (revision := auto_revision()):
        found.append(datamodel.SoftwareRequirement(name="AUTO-07p", version=revision))
    return found


def _environment(label: str, declared=()) -> datamodel.SoftwareEnvironment:
    """The machine, the interpreter and the package set the run actually loaded."""
    from tvbo.utils.machine import cpu_model, gpu_model

    accelerator = os.environ.get("JAX_PLATFORMS") or None
    return datamodel.SoftwareEnvironment(
        name=f"{label}-env",
        platform=platform.platform(),
        cpu_model=cpu_model(),
        gpu_model=gpu_model(),
        version=platform.python_version(),
        environment_type="singularity" if os.environ.get("TVBO_IN_CONTAINER") == "1" else "venv",
        description=f"accelerator: {accelerator}" if accelerator else None,
        requirements=_requirements(declared),
    )


REVISION_FILE = "plan_revision.txt"
"""The file at the root of a workflow kit that states the revision of the plan it was written from, since a kit is run where that plan's repository is not."""

STUDY_FILE = "plan_study.txt"
"""The file at the root of a workflow kit that states the name the plan it was written from records its runs under (:func:`tvbo.run.study.study_id`), which a frozen experiment does not hold."""


def kit_of(plan: Path) -> Path | None:
    """The workflow kit the document *plan* is in, the nearest folder above it that states a revision (:data:`REVISION_FILE`), or ``None`` for one in no kit."""
    return next((folder for folder in Path(plan).resolve().parents if (folder / REVISION_FILE).is_file()), None)


def _git(folder: Path, *arguments: str) -> str | None:
    """What a git command that only reads prints in *folder*, or ``None`` where it fails, as it does outside a repository or without git."""
    command = ["git", "--no-optional-locks", "-C", str(folder), *arguments]
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None


AUTO_REVISION_FILE = "REVISION"
"""The file at the root of an AUTO-07p tree that states its commit, which an image build writes before it drops the tree's repository."""


def auto_revision() -> str | None:
    """The commit of the AUTO-07p tree at ``AUTO_DIR``: what the tree says (:data:`AUTO_REVISION_FILE`), else the commit of the repository the tree is the root of, with ``-dirty`` where git reports a change in a file it tracks. ``None`` where ``AUTO_DIR`` is unset or neither can be read."""
    tree = os.environ.get("AUTO_DIR")
    if not tree:
        return None
    stated = Path(tree, AUTO_REVISION_FILE)
    if stated.is_file():
        return stated.read_text(encoding="utf-8").strip() or None
    if not Path(tree, ".git").exists():
        return None
    return (_git(Path(tree), "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*") or "").strip() or None


def _code_directories(plan: Path, root: Path) -> set[Path]:
    """The directories the code of the study at *root* that *plan* declares is in: the study's own, the one beside *plan*, and the local one a ``code_source`` names. A ``code_source`` in git states its own version."""
    from tvbo.utils import _resolve_code_source
    from tvbo.utils.study_layout import study_path
    from tvbo.utils.yaml_loader import load_as_dict

    directories = {study_path("code_source", base).resolve() for base in (root, plan.parent)}
    declared = load_as_dict(plan).get("code_source") or {}
    return directories | ({_resolve_code_source(declared, plan)} if declared.get("path") else set())


def plan_revision(plan: Path, root: Path) -> str | None:
    """The version of the document *plan* a run of the study at *root* follows, as ``Activity.plan_revision`` states it: what the kit it is in says (:data:`REVISION_FILE`), else the commit its repository is at, with ``-dirty`` where git reports a change in the plan, in a file it names (:func:`tvbo.utils.study_checks.referenced_files`) or in the study's code (:func:`_code_directories`), caches and hidden files aside. ``None`` for a plan git does not hold, one it ignores included."""
    from tvbo.utils.study_checks import is_authored, referenced_files

    plan, root = Path(plan).resolve(), Path(root).resolve()
    if (kit := kit_of(plan)) is not None:
        return (kit / REVISION_FILE).read_text(encoding="utf-8").strip() or None
    found = _git(plan.parent, "rev-parse", "--show-toplevel", "HEAD")
    if found is None:
        return None
    top, commit = found.splitlines()
    status = _git(top, "status", "--porcelain", "-z", "--untracked-files=all", "--no-renames")
    if status is None:
        return None
    changed = {Path(top, entry[3:]) for entry in status.split("\0") if entry}
    if plan not in changed and not _git(top, "ls-files", "--", str(plan)):
        return None
    if not changed:
        return commit
    changed |= {path.resolve() for path in changed}
    in_code = any(
        path.is_relative_to(directory) and is_authored(path, directory)
        for directory in _code_directories(plan, root)
        for path in changed
    )
    return f"{commit}-dirty" if in_code or changed & referenced_files(plan, root) else commit


def build_provenance(
    *,
    container: Path,
    produced_by: str,
    outputs=(),
    used=(),
    root: Path | None = None,
    plan: str | None = None,
    plan_revision: str | None = None,
    experiment_yaml_hash: str | None = None,
    started_at: str | None = None,
    ended_at: str | None = None,
    command: str | None = None,
    declared=(),
    environment: datamodel.SoftwareEnvironment | None = None,
) -> datamodel.Provenance:
    """One container's run, as the ``Provenance`` its sidecar carries.

    Every field is a pointer or read off the artifact: the digest and the output names come from the container itself, the versions from the interpreter, the command from the invocation; *root* is the directory *used* and *plan* are named relative to (:func:`entity_name`), stated from the container's own directory, *plan* names the document the run followed, *plan_revision* its version (:func:`plan_revision`) and *experiment_yaml_hash* digests the experiment as it ran (:func:`experiment_digest`), so whether that document still declares it can be told later. Nothing restates a value the frozen spec around it already carries — which is why the container path is not here either, the sidecar being the container's own.

    BEP028's four records collapse into this one object: its ``activities`` entry is the ``act`` record, ``environment`` carries ``env`` and ``soft`` together as the machine plus one requirement per package, and ``digest`` with ``outputs`` is what ``ent`` said that the spec does not.
    """
    label = prov_label(produced_by)
    ended = ended_at or now()
    placed_in = Path(container).parent.resolve()
    environment = environment or _environment(label, declared)
    activity = datamodel.Activity(
        name=label,
        iri=produced_by,
        command=command if command is not None else _invocation(),
        associated_with=list(dict.fromkeys(["tvbo", *(r.name for r in environment.requirements or [])])),
        used=[str(u) for u in used],
        plan=plan,
        plan_revision=plan_revision,
        started_at=started_at,
        ended_at=ended,
    )
    return datamodel.Provenance(
        date_created=ended,
        generated_by="tvbo",
        outputs=[str(o) for o in outputs],
        digest=[d for d in (digest_of(container),) if d is not None],
        root=Path(os.path.relpath(Path(root).resolve(), placed_in)).as_posix() if root is not None else None,
        experiment_yaml_hash=experiment_yaml_hash,
        activities=[activity],
        environment=environment,
    )


_WEB_ADDRESS = re.compile(r"(https?://)(?:[^/\s@]*@)?([^\s?#]*)\S*")
"""A web address in a command line: its scheme, then its host and path, without the user, query and fragment around them."""


def without_credentials(text: str) -> str:
    """*text* with every web address in it cut to its host and path, since the user or the query of one can hold a password or an access token."""
    return _WEB_ADDRESS.sub(r"\1\2", text)


def _invocation() -> str:
    """The command line, with the executable named rather than located and its web addresses `without_credentials`, as the record is published with the results.

    Two runs of the same study are compared through these records, so a machine-specific interpreter path would differ between them while saying nothing about what was run.
    """
    return without_credentials(" ".join([Path(sys.argv[0]).name, *sys.argv[1:]]))


def placed(path) -> Path:
    """The file *path* as an absolute path, its directory resolved and its own name kept, so a container git-annex replaced by a link into its store is still the file of that name in the dataset."""
    path = Path(path)
    return path.parent.resolve() / path.name


def entity_name(path, root) -> str:
    """*path* (:func:`placed`) named relative to the resolved study *root* when it lies inside it, else absolutely.

    The one spelling a record names every file by, both ends of a ``prov:used`` edge included, so the graph cannot read one artifact as two.
    """
    path, root = placed(path), Path(root).resolve()
    return str(path.relative_to(root) if path.is_relative_to(root) else path)


def recorded_root(sidecar: Path, root: str) -> Path:
    """The directory the record in *sidecar* names its files relative to, from the ``root`` it states."""
    return (Path(sidecar).parent.resolve() / root).resolve()


def _as_mapping(prov: datamodel.Provenance) -> dict:
    """The record as plain data, through the one dumper, so what lands on disk is what the record states and carries no empty slots."""
    from tvbo.utils import to_dict

    return to_dict(prov)


def emit(
    *,
    container: Path,
    produced_by: str,
    outputs=(),
    used=(),
    root: Path | None = None,
    plan: str | None = None,
    plan_revision: str | None = None,
    experiment_yaml_hash: str | None = None,
    started_at: str | None = None,
    ended_at: str | None = None,
    command: str | None = None,
    declared=(),
    environment: datamodel.SoftwareEnvironment | None = None,
) -> Path:
    """Record this run under ``provenance:`` in the container's own sidecar, returning the file written.

    The sidecar already holds the recipe and its ``used:`` edges, so writing here puts what happened beside what was asked for in the one file a reader opens. It is merged rather than replaced, at both levels: the frozen spec is the rest of the document, and the ``provenance`` block itself may already carry assertions this run does not make — the input fingerprints the cross-experiment cache reads — which a wholesale overwrite would silently drop. The slots the run does speak for (:data:`RUN_AUTHORED`) are replaced and not merged, so a claim the previous run made about bytes this one did not write cannot survive. A container written without a sidecar still gets one, because a run that recorded nothing about itself is the case these records exist for.
    """
    import yaml

    from tvbo.data.dataref import sidecar_path

    record = build_provenance(
        container=container,
        produced_by=produced_by,
        outputs=outputs,
        used=used,
        root=root,
        plan=plan,
        plan_revision=plan_revision,
        experiment_yaml_hash=experiment_yaml_hash,
        started_at=started_at,
        ended_at=ended_at,
        command=command,
        declared=declared,
        environment=environment,
    )
    path = sidecar_path(container)
    document = {}
    if path.exists():
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict):
        raise ValueError(f"sidecar {path.name} is not a mapping, so a run cannot record itself in it")
    existing = document.get("provenance") if isinstance(document.get("provenance"), dict) else {}
    kept = {k: v for k, v in existing.items() if k not in RUN_AUTHORED}
    document["provenance"] = {**kept, **_as_mapping(record)}
    path.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


_ALTERED_RUN = re.compile(r"--(?:limit|max-iterations|smoke|rendered|set|duration)\b")
"""The options of ``tvbo run`` under which the parts of a sweep are together no run of the experiment as its spec declares it: those that run less of it or other code (:attr:`tvbo.run.study.RunOptions.as_declared`), and those that change it."""

_SHARD = re.compile(r"--(?:shard|slurm-chunk)[= ](\d+)/(\d+)")
"""The share ``i/N`` of a sweep a recorded ``tvbo run`` command took."""


def _whole_as_declared(commands: list[str]) -> bool:
    """Whether the runs *commands* started are together a run of the experiment as its spec declares it: none altered it (``_ALTERED_RUN``), and every share ``i/N`` of a sharded sweep is among them. A share past the last cell of a sweep writes no container, so a sweep of fewer cells than shares counts as not whole: nothing recorded tells it from one that lost a share."""
    shares = {tuple(map(int, found.groups())) for found in map(_SHARD.search, commands) if found}
    return not any(map(_ALTERED_RUN.search, commands)) and all(
        (i, count) in shares for count in {count for _, count in shares} for i in range(count)
    )


VARIED = "…"
"""What stands in the command of a gathered run for a value its parts do not share."""


def _shared_command(commands: list[str]) -> str:
    """The *commands* that ran the parts of one run as a single line: those that take the same options are stated once, a value they do not share as :data:`VARIED`, and the rest follow one another."""

    def option(word: str) -> str:
        """The name an option gives its value (``--pin=M.g=``), empty for a word that is a value itself, such as a path."""
        return (word[: word.rfind("=") + 1] or word) if word.startswith("-") else ""

    forms: dict[tuple, list] = {}
    for words in map(str.split, commands):
        forms.setdefault(tuple(map(option, words)), []).append(words)
    return " && ".join(
        " ".join(w[0] if len(set(w)) == 1 else f"{option(w[0])}{VARIED}" for w in zip(*form, strict=True))
        for form in forms.values()
    )


def run_of_parts(containers: list, root: Path) -> dict:
    """What the records in the sidecars of *containers*, the parts a sweep ran in, say of the run they are together, as arguments of :func:`emit`; empty when none holds a record.

    The run started when its first part did and used every container a part read, named relative to *root*. Its ``environment`` and ``plan_revision`` are those the parts ran with, never those of the process that gathers them; where parts ran on different machines or versions, a field lists each distinct value once. Its ``command`` is theirs (:func:`_shared_command`), then the one that gathers them. ``experiment_yaml_hash`` is ``None`` when the parts are not together the experiment as declared (:func:`_whole_as_declared`) or one holds no record to tell, and absent otherwise.
    """
    import yaml

    from tvbo.data.dataref import sidecar_path
    from tvbo.utils.yaml_loader import read_recorded

    activities, environments, used = [], [], {}
    for sidecar in map(sidecar_path, containers):
        try:
            document = read_recorded(sidecar)
        except (OSError, yaml.YAMLError):
            continue
        record = document.get("provenance") if isinstance(document, dict) else None
        if not isinstance(record, dict) or not record.get("activities") or not record.get("environment"):
            continue
        activity = record["activities"][0]
        activities.append(activity)
        environments.append(record["environment"])
        if activity.get("used"):
            base = recorded_root(sidecar, record["root"]) if record.get("root") else Path(root)
            used.update(dict.fromkeys(base / name for name in activity["used"]))
    if not activities:
        return {}

    def each(values) -> str | None:
        return ", ".join(dict.fromkeys(str(value) for value in values if value is not None)) or None

    versions: dict[str, list] = {}
    for environment in environments:
        for requirement in environment.get("requirements") or ():
            versions.setdefault(requirement["name"], []).append(requirement.get("version"))
    commands = [str(a["command"]) for a in activities if a.get("command")]
    run = {
        "command": " && ".join(filter(None, [_shared_command(commands), _invocation()])),
        "environment": datamodel.SoftwareEnvironment(
            **{
                **environments[0],
                **{
                    field: each(e.get(field) for e in environments)
                    for field in ("platform", "cpu_model", "gpu_model", "version", "description")
                },
                "requirements": [
                    datamodel.SoftwareRequirement(name=name, version=each(found)) for name, found in versions.items()
                ],
            }
        ),
        "plan_revision": each(a.get("plan_revision") for a in activities),
        "started_at": min((str(a["started_at"]) for a in activities if a.get("started_at")), default=None),
        "used": list(dict.fromkeys(entity_name(path, root) for path in used)),
    }
    if len(activities) < len(containers) or not _whole_as_declared(commands):
        run["experiment_yaml_hash"] = None
    return run


def input_containers(refs, *, results_root, study_root, subject=None, session=None) -> list[str]:
    """The containers a set of ``used:`` DataRefs point at, named the way an entity record names its own.

    Both ends of a ``prov:used`` edge have to spell a container identically or the graph reads one artifact as two, so this relativises against the study root exactly as :func:`read_records` names the entity it produced. A reference that cannot be resolved is dropped rather than raising: provenance describes a run that already succeeded, and a binding this run never had to read is not a reason to fail it. *subject* and *session* are the reading run's own, whose shard a reference to a per-subject cohort reads.
    """
    from tvbo.data import dataref
    from tvbo.utils import as_list

    out: list[str] = []
    for ref in as_list(refs):
        if ref is None:
            continue
        try:
            path = dataref.locate_container(ref, results_root=results_root, subject=subject, session=session)
        except Exception:  # noqa: BLE001 — an unresolvable binding is a missing edge, never a failed run
            continue
        name = entity_name(path, study_root)
        if name not in out:
            out.append(name)
    return out


PROV_ACTIVITY = "prov:Activity"
PROV_ENTITY = "prov:Entity"
PROV_AGENT = "prov:SoftwareAgent"
"""The three PROV-O node types these records describe: what ran, what came out, and what it ran with."""


def package_versions(software: dict | None) -> dict[str, str | None]:
    """``{package: version}`` of the ``soft`` record :func:`read_records` gives a run."""
    return {p.get("name"): p.get("version") for p in (software or {}).get("packages") or () if isinstance(p, dict)}


def read_records(study_root: Path | str, results: Path | str | None = None) -> dict[str, dict]:
    """Every run *study_root* has recorded, keyed by its label, in BEP028's four-kind shape.

    The records live one per container, in that container's sidecar; this reads the study's results directory back as the set they collectively form. The four kinds are reconstructed rather than stored: ``act`` is the activity, ``ent`` is what the sidecar's own location, ``root``, ``outputs``, ``digest`` and ``experiment_yaml_hash`` say about the container, the root absolute, the sidecar named too and each checksum as ``{function: hex digest}``, and ``env``/``soft`` are the environment and the requirements it aggregates. A consumer written against BEP028 therefore reads a tvbo study without knowing where the four went.

    An entity is named here exactly as :func:`input_containers` names it at the other end of a ``prov:used`` edge, or the graph reads one artifact as two: relative to the root its record states (:func:`recorded_root`), and to *study_root* where the record states none. *results* is the directory the sidecars are in, the study's results directory unless a run was redirected with ``-o`` (:func:`tvbo.run.study.results_root`).

    A sidecar with no ``provenance:`` is skipped rather than faulted: it describes a container written before the run recorded itself, and refusing to read the directory would lose every record that is there.

    One producer can write several containers — a cohort experiment fans into one per subject — and they share a label. Those are keyed ``<label>/<container stem>`` rather than collapsed onto the label, because keying them all the same would report the fan-out as the single run that happened to be read last.
    """
    import yaml

    from tvbo.utils.study_layout import study_path
    from tvbo.utils.yaml_loader import read_recorded

    study_root = Path(study_root)
    results_root = Path(results) if results is not None else study_path("results", root=study_root)
    by_label: dict[str, list[tuple[Path, dict]]] = {}
    if not results_root.is_dir():
        return {}
    for path in sorted(results_root.glob("*.yaml")):
        try:
            document = read_recorded(path)
        except yaml.YAMLError:
            continue
        record = (document or {}).get("provenance") if isinstance(document, dict) else None
        if not isinstance(record, dict) or not record.get("activities"):
            continue
        activity = (record.get("activities") or [{}])[0]
        environment = dict(record.get("environment") or {})
        requirements = environment.pop("requirements", []) or []
        container = path.with_suffix(".h5")
        root = recorded_root(path, record["root"]) if record.get("root") else study_root.resolve()
        by_label.setdefault(prov_label(activity.get("iri") or ""), []).append(
            (
                path,
                {
                    "act": activity,
                    "ent": {
                        "root": str(root),
                        "container": entity_name(container, root),
                        "sidecar": entity_name(path, root),
                        "produced_by": activity.get("iri"),
                        "outputs": record.get("outputs"),
                        "experiment_yaml_hash": record.get("experiment_yaml_hash"),
                        "digest": {
                            name: entry.get("value") if isinstance(entry, dict) else entry
                            for name, entry in (record.get("digest") or {}).items()
                        },
                        "generated_by": record.get("generated_by"),
                    },
                    "env": environment,
                    "soft": {"packages": requirements},
                },
            )
        )
    return {
        (label if len(found) == 1 else f"{label}/{path.stem}"): record
        for label, found in by_label.items()
        for path, record in found
    }


def provenance_graph(study_root: Path | str) -> dict:
    """The runs *study_root* has recorded, as one PROV-O typed graph of nodes and edges.

    The inverse of :func:`emit`: the records say what happened one container at a time, and this reads the set back as the derivation it collectively describes. A file is named relative to *study_root* when it lies inside it, else absolutely (:func:`entity_name`), whichever root its record names it from. Every node carries its PROV-O type so a consumer draws or queries the graph by what a node IS — an activity, the entity it generated, the software agent it ran with — rather than by where the filename put it.

    Three relations come out of the four record kinds. An entity ``prov:wasGeneratedBy`` the activity of its own label; that activity ``prov:wasAssociatedWith`` each package named in ``associated_with``, one agent per package at the version the software record's ``packages`` say ran, so runs made months apart never share one version; and it ``prov:used`` each entity its ``used`` list points at, which is what makes a chain of runs one graph rather than a pile of independent ones. An entity that is only ever used and never generated here still becomes a node, because a reference to something this study did not produce is exactly what an external input looks like. The association with the agent the record credits, its ``generated_by``, carries the ``plan`` that agent followed: the IRI of the experiment or analysis that ran.
    """
    sets = read_records(study_root)
    nodes: dict[str, dict] = {}
    edges: list[dict] = []

    def node(node_id: str, node_type: str, label: str, **attrs) -> str:
        existing = nodes.setdefault(node_id, {"id": node_id, "type": node_type, "label": label})
        existing.update({k: v for k, v in attrs.items() if v is not None})
        return node_id

    def file(name: str, root: str) -> str:
        return entity_name(Path(root) / name, study_root)

    for label, record in sorted(sets.items()):
        activity, entity, software = record["act"], record["ent"], record["soft"]
        act_id = None
        if activity:
            act_id = node(
                f"activity:{label}",
                PROV_ACTIVITY,
                label,
                command=activity.get("command"),
                started_at=activity.get("started_at"),
                ended_at=activity.get("ended_at"),
            )
        if entity:
            container = file(entity["container"], entity["root"])
            ent_id = node(
                f"entity:{container}",
                PROV_ENTITY,
                container,
                outputs=entity.get("outputs"),
                produced_by=entity.get("produced_by"),
            )
            if act_id:
                edges.append({"source": ent_id, "target": act_id, "relation": "prov:wasGeneratedBy"})
        if act_id:
            versions = package_versions(software)
            credited = (entity or {}).get("generated_by")
            for package in activity.get("associated_with", []) or []:
                version = versions.get(package)
                agent = node(
                    f"agent:{package}" + (f"@{version}" if version else ""), PROV_AGENT, str(package), version=version
                )
                edge = {"source": act_id, "target": agent, "relation": "prov:wasAssociatedWith"}
                if package == credited and activity.get("iri"):
                    edge["plan"] = activity["iri"]
                edges.append(edge)
            for name in activity.get("used", []) or []:
                used = file(name, entity["root"])
                edges.append({"source": act_id, "target": node(f"entity:{used}", PROV_ENTITY, used), "relation": "prov:used"})
    return {"nodes": list(nodes.values()), "edges": edges}


def provenance_rdf(study_root: Path | str):
    """The runs *study_root* has recorded, as W3C PROV-O RDF: the model NIDM and BIDS-Prov both build on.

    :func:`provenance_graph` written out as triples, its CURIEs expanded by the prefixes the schema declares. A file is named by its BIDS URI, ``bids::<path in the study>``, as BEP028 names it, so the graph holds wherever the dataset is moved; a file outside the study keeps the absolute ``file:`` IRI it was recorded under. Activities and agents have no file of their own and are named inside the dataset, ``bids::prov#activity-<label>`` and ``bids::prov#agent-<package>@<version>``, and so is a plan recorded without a scheme, ``bids::prov#plan-<name>``, which a relative IRI would let each reader resolve against its own base.

    An association that carries a plan is also written qualified: a ``prov:qualifiedAssociation`` whose ``prov:agent`` is the agent the record credits and whose ``prov:hadPlan`` is the IRI of the experiment or analysis that ran. A software agent is typed ``prov:Agent`` as well, and a plan ``prov:Entity``, the classes PROV-O derives them from, so a reader that does not reason over RDFS still finds every agent and entity.

    Returns:
        An ``rdflib.Graph``; its ``serialize(format="turtle")`` or ``serialize(format="json-ld")`` writes it.
    """
    from urllib.parse import quote

    from rdflib import BNode, Graph, Literal, URIRef
    from rdflib.namespace import PROV, RDF, RDFS, XSD

    from tvbo.adapters.bids import OWN_DATASET, bids_uri
    from tvbo.data.registry import encoded_iri
    from tvbo.datamodel.dialect import expand_curie, schema_namespaces
    from tvbo.utils import as_list

    graph = Graph(bind_namespaces="core")
    namespaces = schema_namespaces()
    for prefix in ("prov", "tvbo", "schema"):
        graph.bind(prefix, namespaces[prefix])
    attributes = {
        "label": (RDFS.label, None),
        "command": (URIRef(namespaces["tvbo"] + "command"), None),
        "started_at": (PROV.startedAtTime, XSD.dateTime),
        "ended_at": (PROV.endedAtTime, XSD.dateTime),
        "outputs": (URIRef(namespaces["tvbo"] + "outputs"), None),
        "version": (URIRef(namespaces["schema"] + "softwareVersion"), None),
    }

    def plan_iri(plan: str) -> URIRef:
        """The IRI of a recorded plan (:func:`tvbo.data.registry.encoded_iri`)."""
        return URIRef(encoded_iri(expand_curie(plan))) if ":" in plan else iri(f"plan:{plan}")

    def iri(node_id: str) -> URIRef:
        """The IRI of a :func:`provenance_graph` node: its BIDS URI for a file, a ``bids::prov#`` name for the rest."""
        kind, _, name = node_id.partition(":")
        if kind != "entity":
            return URIRef(f"{OWN_DATASET}prov#{kind}-{quote(name, safe='/@')}")
        return URIRef(Path(name).as_uri() if Path(name).is_absolute() else bids_uri(name))

    described = provenance_graph(study_root)
    named = {node["id"]: iri(node["id"]) for node in described["nodes"]}
    for node in described["nodes"]:
        subject = named[node["id"]]
        graph.add((subject, RDF.type, URIRef(expand_curie(node["type"]))))
        if node["type"] == PROV_AGENT:
            graph.add((subject, RDF.type, PROV.Agent))
        for key, (predicate, datatype) in attributes.items():
            graph += [(subject, predicate, Literal(value, datatype=datatype)) for value in as_list(node.get(key))]
    for edge in described["edges"]:
        source, target = named[edge["source"]], named[edge["target"]]
        graph.add((source, URIRef(expand_curie(edge["relation"])), target))
        if edge.get("plan"):
            plan = plan_iri(edge["plan"])
            association = BNode()
            graph += [
                (source, PROV.qualifiedAssociation, association),
                (association, RDF.type, PROV.Association),
                (association, PROV.agent, target),
                (association, PROV.hadPlan, plan),
                (plan, RDF.type, PROV.Plan),
                (plan, RDF.type, PROV.Entity),
            ]
    return graph
