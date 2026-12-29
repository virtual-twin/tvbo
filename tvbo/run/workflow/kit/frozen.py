"""The specs and scripts a kit freezes."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from tvbo.run.study.errors import StudyRunError
from tvbo.run.workflow.config import workflow_config_from_spec
from tvbo.run.workflow.kit.code import bundle_callable_modules
from tvbo.run.workflow.kit.files import bundle_script_artifacts, fan_out_subjects, stage_sourced_parameters, write_listing
from tvbo.run.workflow.kit.names import FIGURE_SPECS, STUDY_SPEC, kit_dataset_id

logger = logging.getLogger(__name__)


def _network_has_matrices(net) -> bool:
    """True when a network carries a real connectome (more than a placeholder node).

    A metadata-only experiment has ``number_of_nodes in (None, 0, 1)`` and no weights; such a network round-trips fine as inline YAML and needs no companion file.
    """
    if net is None:
        return False
    n = getattr(net, "number_of_nodes", None)
    if n and n > 1:
        return True
    try:
        import numpy as _np

        m = net.matrix("weight")
        return m is not None and int(_np.prod(m.shape)) > 1
    except Exception:
        return False


CONNECTOME = "network"
"""The name an experiment's own connectome is frozen under beside its spec: ``<name>.yaml``, its arrays in ``<name>.h5``."""


def networks_parameters_read(experiment) -> list[tuple[object, Path]]:
    """``(used, sidecar)`` for each parameter of *experiment* that reads a network's quantity through ``used:``, such as its node strengths: the reference, and the file of the network it names (:func:`tvbo.specify.sources.files.names_a_network`)."""
    from tvbo.specify.pytree import traverse_metadata
    from tvbo.specify.sources.files import names_a_network

    source_dir = experiment.reference_context()["source_dir"]
    found = []

    def read(_name, param, _path):
        path = names_a_network(param.used, source_dir)
        if path is not None:
            found.append((param.used, path))

    traverse_metadata(experiment, callback=read)
    return found


def _freeze_referenced_networks(experiment, spec_dir: Path, restore: list[tuple[object, str, object]]) -> None:
    """Freeze every Network the run reads besides its own connectome into *spec_dir*: one an observation reaches through ``data_source``, and one a parameter reads a quantity of through ``used:`` (:func:`networks_parameters_read`).

    A kit is self-contained only if EVERY network the run reads travels with it, not just the experiment's own connectome. An EEG/MEG/iEEG observation names its sensor array — and the gain matrix projecting regions onto it — through ``data_source.path``, and a parameter such as a region's node strength names its network by ``iri``; each resolves on the author's machine against the curated database or the study's own ``spec/`` and against neither on a compute node. Each such network is resolved as its readers read it (:func:`tvbo.specify.sources.network_io.load_declared_network`, running its ``graph_generator``, so a gain built from inputs the study may not redistribute is baked as numbers rather than as a path into ``sourcedata/``), saved beside the frozen spec under its own name, and the ``path`` or ``iri`` naming it rewritten to the bundled copy. Two networks of one name are refused, since one copy would stand for both, and so is one of the name the experiment's own connectome is frozen under (:data:`CONNECTOME`), which would overwrite it.

    Each reference is rewritten through :func:`_rewrite`, which records it in *restore* — the caller owns that list and undoes it in a ``finally``, so a network that fails to resolve halfway through leaves no half-rewritten spec behind. A ``data_source`` path that does not resolve is fatal (`StudyRunError`), like an unresolvable dataset file: silently keeping the author's path ships a kit that fails on every node.
    """
    from tvbo.explore.database import database_dir
    from tvbo.specify.records import keyed_items
    from tvbo.specify.sources.network_io import load_declared_network

    source_file = getattr(experiment, "_source_file", None)
    try:
        curated = database_dir("Network")
    except Exception:  # no curated database on this install; the other bases still apply
        curated = None
    bases = [Path(source_file).parent if source_file else None, Path.cwd() / "spec", curated]
    named: list[tuple[object, str, Path]] = []
    for _name, obs in keyed_items(getattr(experiment, "observations", None), "observations"):
        ds = getattr(obs, "data_source", None)
        original = str(getattr(ds, "path", "") or "") if ds is not None else ""
        # Only a YAML reference is a Network; a `.mat`/`.npy` data_source is an array the dataset bundling handles, and rewriting its path here would break that.
        if not original or not original.endswith((".yaml", ".yml")):
            continue
        resolved = Path(original)
        if not resolved.is_absolute():
            for base in bases:
                if base and (Path(base) / original).exists():
                    resolved = Path(base) / original
                    break
        if not resolved.exists():
            raise StudyRunError(
                f"observation {getattr(obs, 'name', '?')!r} names data_source {original!r}, which "
                "does not resolve; a kit cannot bake a network it cannot find."
            )
        named.append((ds, "path", resolved))
    named += [(used, "iri", path) for used, path in networks_parameters_read(experiment)]
    connectome = _network_has_matrices(getattr(experiment, "network", None))
    frozen = {CONNECTOME: "the experiment's own network"} if connectome else {}
    spec_dir.mkdir(parents=True, exist_ok=True)
    for path in dict.fromkeys(p.resolve() for _, _, p in named):
        if path.stem in frozen:
            raise StudyRunError(
                f"{frozen[path.stem]} and the network {path} would both be frozen as {path.stem}.yaml beside the spec; rename one of them."
            )
        frozen[path.stem] = f"the network {path}"
        load_declared_network(path).save(spec_dir / f"{path.stem}.yaml", binary_format="h5")
        logger.info(f"wrote spec/{path.stem}.yaml + spec/{path.stem}.h5")
    for holder, slot, path in named:
        _rewrite(restore, holder, slot, f"{path.stem}.yaml")


def _freeze_spec_yaml(
    experiment,
    spec_dir: Path,
    *,
    workflow_spec: dict | None = None,
    dataset_bids_root: str | None = None,
    subject_details: bool = False,
) -> str:
    """Render the experiment as a self-contained YAML spec next to *spec_dir*.

    When the experiment has a connectome, its matrices are saved as an HDF5 companion (``network.h5``, :data:`CONNECTOME`) with a YAML sidecar (``network.yaml``) and the rendered spec references them through ``network.data_file`` while preserving any inline coupling / transforms / parameters. Without a connectome the plain metadata render already round-trips. The networks its observations and parameters read are saved beside it too (:func:`_freeze_referenced_networks`). Every slot the freeze rewrites on *experiment* is recorded where it is rewritten (:func:`_rewrite`) and restored, in reverse order, before this returns.

    The reference is built by :meth:`Network.as_data_file_reference`, which is also what freezes a result's provenance sidecar — one definition of "what a network has to carry to still be itself", since a field missing from only one of the two is a kit that fails on the compute node while the sidecar looks fine.

    *workflow_spec* is the effective merged workflow config (study < experiment < ``--set``). When given, the frozen spec's ``workflow`` block is rewritten to it, so the spec records exactly what ran and re-emits identically without the flags.

    *dataset_bids_root* rewrites the frozen ``dataset.bids_root`` to the kit's bundled tree (a path relative to *spec_dir*, see :func:`bundle_dataset`) instead of the author's machine-specific path, and the frozen dataset then lists exactly the subjects the experiment fans over, since that tree may also hold other experiments' subjects. An experiment with no dataset of its own, which reads a cohort one of its study's datasets declares, is frozen with one that holds that tree and the cohorts (:func:`kit_dataset_id`).

    A list the study keeps out of its recipe stays out of the frozen one. Subjects read from ``dataset.subjects_file``, whether or not the kit bundles the dataset's files, and the members of a bundled cohort read from ``members_file`` or admitted by a ``rule`` are written to files beside the frozen spec (:func:`write_listing`) and the frozen dataset names those files, so the kit carries each list as data and its specification states no identifier the study's does not.

    A kit is copied to other machines, so of its dataset and subjects it carries what its runs compute from and not what the study states about them (:func:`tvbo.specify.sources.cohort.undescribed`), unless *subject_details* asks for that too.
    """
    from tvbo.specify.datamodel import Dataset
    from tvbo.specify.records import keyed_items
    from tvbo.specify.sources.cohort import dataset_subjects, find_cohort, lists_from_file, subject_entries, undescribed

    net = getattr(experiment, "network", None)
    has_net = _network_has_matrices(net)

    own_ds = getattr(experiment, "dataset", None)
    ds = own_ds
    if own_ds is None and dataset_bids_root is not None:
        ds = Dataset(dataset_id=kit_dataset_id(experiment))
    subjects_file = getattr(ds, "subjects_file", None) if ds is not None else None
    rebundle = dataset_bids_root is not None and ds is not None
    # Read while the dataset still names its own root and files, and before anything below needs restoring.
    bundled = experiment.bundled_cohorts() if rebundle and hasattr(experiment, "bundled_cohorts") else []
    fan_out = [str(s) for s in experiment.dataset_subject_ids()] if rebundle else []
    lists = rebundle or subjects_file
    listed = dataset_subjects(ds, experiment.reference_context()["source_dir"]) if lists else {}
    declaring = {str(c.cohort_id): find_cohort(experiment.reference_datasets(), c.cohort_id) for c in bundled}
    in_files = {cohort_id for cohort_id, (_, cohort) in declaring.items() if lists_from_file(cohort)}
    # A dataset that takes in the cohorts of another names no repository, which would then be stated of the other's files.
    elsewhere = any(str(dataset.dataset_id) != str(ds.dataset_id) for dataset, _ in declaring.values())
    restore: list[tuple[object, str, object]] = []
    written: dict = {}
    subjects = listed
    try:
        if rebundle:
            if own_ds is None:
                _rewrite(restore, experiment, "dataset", ds)
            _rewrite(restore, ds, "bids_root", dataset_bids_root)
            subjects = fan_out_subjects(listed, fan_out)
            for cohort in bundled:
                if str(cohort.cohort_id) in in_files:
                    cohort.members_file = write_listing(
                        spec_dir, "cohort", cohort.cohort_id, [str(m) for m in cohort.members], written
                    )
                    cohort.members = []
            if bundled:
                ids = {str(c.cohort_id) for c in bundled}
                kept = [c for _, c in keyed_items(ds.cohorts, "cohorts") if str(c.cohort_id) not in ids]
                _rewrite(restore, ds, "cohorts", {str(c.cohort_id): c for c in kept + bundled})
        if lists:
            _rewrite(restore, ds, "subjects", subjects)
        if elsewhere:
            _rewrite(restore, ds, "repository", None)
        if ds is not None and not subject_details:
            ds = undescribed(ds)
            _rewrite(restore, experiment, "dataset", ds)
        if subjects_file:
            entries = [{"subject_id": sid, **_to_plain(entry)} for sid, entry in subject_entries(ds.subjects).items()]
            _rewrite(restore, ds, "subjects", {})
            _rewrite(restore, ds, "subjects_file", write_listing(spec_dir, "dataset", ds.dataset_id, entries, written))
        if workflow_spec:
            effective = workflow_config_from_spec(workflow_spec)
            if effective is not None:
                _rewrite(restore, experiment, "workflow", effective)
        _freeze_referenced_networks(experiment, spec_dir, restore)
        if not has_net:
            return experiment.render(format="yaml")

        spec_dir.mkdir(parents=True, exist_ok=True)
        # Bake real node labels into the frozen connectome so the kit is self-contained and label reconciliation works on reload (the bids- block that would hydrate them is dropped from the frozen spec).
        if hasattr(experiment, "bake_real_node_labels"):
            experiment.bake_real_node_labels()
        net.save(spec_dir / f"{CONNECTOME}.yaml", binary_format="h5")
        logger.info(f"wrote spec/{CONNECTOME}.yaml + spec/{CONNECTOME}.h5")

        _rewrite(restore, experiment, "network", net.as_data_file_reference(f"{CONNECTOME}.h5"))
        return experiment.to_yaml()
    finally:
        for obj, slot, original in reversed(restore):
            setattr(obj, slot, original)


def _rewrite(restore: list[tuple[object, str, object]], obj, slot: str, value) -> None:
    """Set *slot* of *obj* to *value* for a freeze, appending what it held to *restore*, which the freeze sets back in reverse order when it ends."""
    restore.append((obj, slot, getattr(obj, slot, None)))
    setattr(obj, slot, value)


def _to_plain(entry) -> dict:
    """A subject entry as the mapping a list file states for it, without its identifier; a bare identifier states nothing more."""
    from tvbo.specify.records import to_dict

    return {} if isinstance(entry, str) else {k: v for k, v in to_dict(entry).items() if k != "subject_id"}


def reads_transform(record, *, source_dir=None) -> bool:
    """Whether *record* (a spec as plain data, or a datamodel object) holds a ``used:`` reference naming a ``transform`` anywhere in it, the one kind of binding a figure's ``code_modules`` may have to register before a run resolves it; given the *source_dir* its references resolve against, a ``used:`` naming a network (:func:`tvbo.specify.sources.files.names_a_network`) counts too, since the network resolves its layers with their own transforms applied, which *record* does not show."""
    from types import SimpleNamespace

    from tvbo.specify.sources.files import names_a_network

    if hasattr(record, "model_dump"):
        record = record.model_dump(exclude_none=True)
    if isinstance(record, dict):
        used = record.get("used")
        if isinstance(used, dict) and (
            used.get("transform") or (source_dir is not None and names_a_network(SimpleNamespace(**used), source_dir))
        ):
            return True
        return any(reads_transform(v, source_dir=source_dir) for v in record.values())
    return isinstance(record, list) and any(reads_transform(v, source_dir=source_dir) for v in record)


def spec_reads_transform(spec_dir: Path) -> bool:
    """Whether a spec the kit froze into *spec_dir* reads a ``used:`` transform (:func:`reads_transform`): the experiment's own and the networks frozen beside it, which carry their ``used:`` layers with them; a file that does not read as one YAML document is passed over."""
    import yaml

    from tvbo.specify.sources.yaml_loader import read_recorded

    def _read(f: Path):
        try:
            return read_recorded(f)
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            return None

    return any(reads_transform(_read(f)) for f in sorted(spec_dir.glob("*.yaml")))


def freeze_study_analyses(study, study_key, out_dir: Path) -> bool:
    """Freeze the study's analyses, and the targets whose quantities they read, as the author declared them into the kit's :data:`STUDY_SPEC`, under the study's identity (*study_key*, :func:`_load_spec`, and its ``citekey``), and copy the modules they call into its ``code/``; True when any module was copied.

    The frozen study holds every analysis, so a rule finds each transient one it recomputes. It holds no experiment, since an analysis rule reads every experiment container from the results directory; the code its analyses call travels in ``code/``, which each rule puts on ``PYTHONPATH``, so it declares no ``code_source``. The identity is kept so the provenance a rule records names the study the authoring run names. The file a ``table:`` converts stays behind: the kit carries the container its conversion wrote (:func:`stage_table_conversions`), and no rule opens the ``source`` the frozen declaration names.
    """
    import yaml

    from tvbo.specify.elaboration.analyses import analysis_refs, study_analyses
    from tvbo.specify.sources import yaml_loader
    from tvbo.specify.sources.quantities import quantities

    declared = yaml_loader.load_as_dict(str(study._source_file))
    read = {str(ref.quantity) for a in study_analyses(study) for ref in analysis_refs(a) if ref.quantity is not None}
    owners = {str(target.id) for name, (target, _) in quantities(study.targets).items() if name in read}
    targets = [t for t in declared.get("targets") or [] if str(t["id"]) in owners]
    citekey = getattr(study, "citekey", None)
    record = {
        "tvbo_class": "tvbo:SimulationStudy",
        "key": str(study_key),
        **({"citekey": str(citekey)} if citekey else {}),
        "title": str(study.title or study_key),
        "analyses": declared.get("analyses"),
        **({"targets": targets} if targets else {}),
    }
    text = yaml.safe_dump(record, sort_keys=False)
    study_spec = out_dir / STUDY_SPEC
    study_spec.parent.mkdir(parents=True, exist_ok=True)
    study_spec.write_text(text, encoding="utf-8")
    return bundle_callable_modules(text, out_dir)


def freeze_experiment_spec(
    experiment,
    spec_path: Path,
    out_dir: Path,
    *,
    workflow_spec: dict,
    bundle_root: str | None,
    written: set[Path],
    subject_details: bool = False,
) -> bool:
    """Freeze *experiment* to *spec_path*, copy the custom modules it names into the kit's ``code/`` and the files its parameters read through a relative ``source`` into its ``constants/``; True when any module was copied.

    Its connectome and every network its observations and parameters read are saved beside *spec_path* (see :func:`_freeze_spec_yaml`), which also records *workflow_spec* as the effective ``workflow`` block and *bundle_root* — the relative root of a dataset already bundled there — as ``dataset.bids_root``. The sourced files are staged by :func:`stage_sourced_parameters`, with *written* the emission's record of the files it has placed.
    """
    yaml_text = _freeze_spec_yaml(
        experiment,
        spec_path.parent,
        workflow_spec=workflow_spec,
        dataset_bids_root=bundle_root,
        subject_details=subject_details,
    )
    spec_path.write_text(yaml_text, encoding="utf-8")
    stage_sourced_parameters(experiment, out_dir, written)
    return bundle_callable_modules(yaml_text, out_dir)


def authoring_results(experiment):
    """The results directory of the study *experiment* was loaded from (:func:`tvbo.specify.sources.references.reference_results_root`), which holds what its kit stages; ``None`` for one loaded from no study."""
    from tvbo.specify.sources.references import reference_results_root

    return reference_results_root(source_dir=experiment.reference_context()["source_dir"])


def freeze_backend_script(
    spec_path: Path, results_root, out_dir: Path, backend_name: str, key: str, written: set[Path] | None = None
) -> str | None:
    """Freeze the backend script of *spec_path*, a spec the kit froze, under ``out_dir/scripts/<key>.<ext>``, staging every array it loads into ``constants/`` (:func:`bundle_script_artifacts`, with *written* the emission's record of the files it has placed).

    The rendered tvboptim/jax/… code imports only stable tvbo runtime modules (never codegen), so a kit executes it as-is via ``tvbo run … --rendered`` — no code generation on the node. Returns the kit-relative path, or ``None`` when the render fails, in which case the kit falls back to re-rendering from the frozen spec and a warning names the experiment and the error, since that run is no longer the frozen code the kit was meant to carry. A deliberate abort (`StudyRunError`), such as two staged arrays under one name, stops the emission.

    The script is the code spec mode renders on the node: the frozen spec, loaded from *spec_path*, rendered through :meth:`SimulationExperiment.render` inside :meth:`SimulationExperiment.references_bound`, which binds its references as a run binds them, against *results_root*, the results of the authoring study, which hold what the kit stages. It renders with the kit's ``constants/`` as ``$TVBO_CONSTANTS_DIR``, as a kit rule does, so it reads the files the kit staged there and stages what its bound arguments hold there. So it reads the network and the files the kit carries, never the author's files a network loaded from a BIDS folder names, and, since ``render`` configures the experiment first, it is the code ``run()`` executes: a network whose delays all vanish (an infinite conduction speed, or tract lengths of zero) freezes the instantaneous coupling a run integrates, not the delayed coupling its couplings declare. The script is frozen before any subject runs, so an experiment that reads the running subject's own member of a cohort is left unbound (*subject_pending*), and each subject's run binds its own member on the node.
    """
    from unittest import mock

    from tvbo import SimulationExperiment
    from tvbo.generate import formats as _export

    try:
        fmt = _export.resolve(backend_name)
        ext = (fmt.extension or ".py").lstrip(".")
        frozen = SimulationExperiment.from_file(str(spec_path))
        constants = str((out_dir / "constants").resolve())
        with (
            mock.patch.dict(os.environ, {"TVBO_CONSTANTS_DIR": constants}),
            frozen.references_bound(results_root, subject_pending=True),
        ):
            code = frozen.render(backend_name)
        scripts_dir = out_dir / "scripts"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        path = scripts_dir / f"{key}.{ext}"
        path.write_text(code, encoding="utf-8")
        rel = str(path.relative_to(out_dir))
        logger.info(f"wrote {rel}")
        staged = bundle_script_artifacts(code, out_dir, written)
        if staged:
            logger.info(f"staged {staged} producer constant(s) → constants/")
        return rel
    except StudyRunError:
        raise
    except Exception as exc:
        logger.warning(
            f"experiment {key}: its {backend_name!r} script did not render ({exc}), so its kit runs it in spec mode"
        )
        return None


def frozen_files(out_dir: Path) -> list[Path]:
    """Every file an emission freezes again in the kit at *out_dir*: those under ``spec/`` and ``scripts/`` and the figure declarations."""
    return [f for top in ("spec", "scripts", FIGURE_SPECS) for f in (out_dir / top).rglob("*")]
