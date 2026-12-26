"""The subjects of an experiment's dataset, the observations read of each and the files a kit takes along."""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np
import xarray as xr

from tvbo.specify.methods._runtime import _dm
from tvbo.specify.records import keyed_items
from tvbo.specify.sources import cohort as _cohort

logger = logging.getLogger(__name__)


class Dataset:
    """The subjects of an experiment's dataset, the observations read of each and the files a kit takes along."""

    def bake_real_node_labels(self) -> bool:
        """Replace the model network's placeholder labels with real ones in place.

        A network sourced by a ``bids:`` entity block carries only ``region_N`` placeholders until run time; freezing drops that block, so the real labels (hydrated from the db) are written onto the network's nodes here. This keeps a frozen kit self-contained and label reconciliation (never positional) working on reload. Returns True when labels were applied.
        """
        net = getattr(self, "network", None)
        nodes = list(getattr(net, "nodes", None) or []) if net is not None else []
        real_labels = self._resolve_model_node_labels()
        if not real_labels or len(real_labels) != len(nodes):
            return False
        if [str(getattr(nd, "label", "")) for nd in nodes] == real_labels:
            return False
        for nd, lbl in zip(nodes, real_labels, strict=True):
            nd.label = lbl
        return True

    def _resolve_model_node_labels(self) -> list:
        """Real node labels of the model network, hydrated if needed.

        A network sourced by a ``bids:`` entity block loads its weights lazily, so at parse time its node labels can be placeholders (``region_<i>``). Label reconciliation needs the true labels, so when the current ones look like placeholders this resolves the ``bids:`` entities against the tvbo database and reads the matched connectome's labels. Returns the existing labels unchanged when they are already real.
        """
        net = getattr(self, "network", None)
        if net is None:
            return []
        labels = [str(lbl) for lbl in (net.node_labels or [])]
        placeholder = bool(labels) and all(re.fullmatch(r"region_\d+", lbl) for lbl in labels)
        if labels and not placeholder:
            return labels
        # Placeholder path — resolving from the db is a directory glob + a sidecar parse, so cache it (the bids block + db are stable for the experiment).
        cached = getattr(self, "_model_labels_from_bids", None)
        if cached is not None:
            return cached
        bids = getattr(net, "bids", None)
        if bids is None:
            return labels
        from tvbo.explore.database.networks import networks_with

        ents = _cohort.short_entities(bids)
        matches = networks_with(ents) if ents else []
        if len(matches) == 1:
            resolved = [str(lbl) for lbl in _dm().Network.load(str(matches[0])).node_labels]
            self._model_labels_from_bids = resolved
            return resolved
        return labels

    @property
    def dataset_observation_targets(self) -> dict:
        """Map each dataset-sourced observation to its measure name.

        Recognises ``source: [dataset.subject.<measure>]`` pointers — the per-subject empirical target selected by the observation's ``query`` under ``dataset.bids_root``. Returns e.g. ``{'empirical_fc': 'fc'}``; empty when no observation is dataset-sourced.
        """
        out: dict = {}
        for name, obs in keyed_items(self.observations, "observations"):
            src = getattr(obs, "source", None)
            if isinstance(src, (list, tuple)):
                src = src[0] if src else None
            if src is not None and hasattr(src, "name"):
                src = src.name
            s = str(src) if src is not None else ""
            if s.startswith("dataset.subject."):
                out[name] = s.split(".")[-1]
        return out

    @staticmethod
    def _bids_query_dict(query) -> tuple[dict, str | None]:
        """Split a ``BidsEntities`` query into (key-value entities, suffix).

        Maps the schema's attribute names to the short entity keys that :func:`tvbo.explore.database.stem_entities` emits. ``suffix`` is returned separately because it is the trailing filename component, not a ``key-value`` entity.
        """
        return _cohort.query_entities(query)

    @staticmethod
    def _match_subject_files(files, ents: dict, suffix: str | None):
        """Yield (subject, path) for files whose parsed entities match *ents* + *suffix*."""
        return _cohort.match_subject_files(files, ents, suffix)

    def _find_subject_file(self, root: Path, subject: str, query, session=None) -> Path:
        """Resolve the single per-subject file under *root* matching *query*, of the running *session* where the subject has several."""
        return _cohort.subject_file(root, subject, *self._bids_query_dict(query), session=session)

    def _find_subject_file_by_entities(self, root: Path, subject: str, ents: dict, suffix: str | None) -> Path:
        """Resolve the single per-subject file under *root* matching *ents* + *suffix*.

        The entity-level form of :meth:`_find_subject_file`, for a read that follows no running session: callers that need to tighten or override the query entities (a kit bundling one atlas variant out of several) build the ``(ents, suffix)`` pair themselves.
        """
        return _cohort.subject_file(root, subject, ents, suffix)

    @staticmethod
    def _reconcile_mode(obs) -> str:
        """The ``reconcile`` mode of an observation as a plain string (default by_label)."""
        m = getattr(obs, "reconcile", None)
        return str(getattr(m, "value", m) or "by_label")

    def _dataset_bids_root(self) -> Path:
        """``dataset.bids_root`` as a Path, or a clear error if a dataset target needs it.

        A relative root resolves against the spec file's directory (exactly like a network ``data_file``), so a kit that bundles its per-subject data under ``spec/dataset`` and records ``bids_root: dataset`` resolves on any host regardless of the working directory it is run from.
        """
        ds = getattr(self, "dataset", None)
        if ds is None or not getattr(ds, "bids_root", None):
            raise ValueError("A dataset-sourced observation needs experiment.dataset.bids_root.")
        source = getattr(self, "_source_file", None)
        return _cohort.dataset_root(ds, Path(source).parent if source else None)

    def _target_canonical_labels(self, target_net) -> list:
        """Each target node's label mapped to the model's canonical label, target order.

        Alias-aware: a target label that equals a model node's ``label`` or any of its ``alternateName`` entries maps to that node's canonical label; an unmatched label is returned unchanged (it will not intersect the model set and so is excluded from the reconciliation, counting against coverage). Mapping is by name only — a target whose nodes are permuted still maps correctly.
        """
        amap = self.network.region_alias_map()
        return [amap.get(str(tl), str(tl)) for tl in target_net.node_labels]

    def _shared_labels(self, model_labels: list, target_net) -> list:
        """Canonical labels shared by the model network and a target, in model order.

        Keyed and alias-aware (never positional): the target's labels are mapped to the model's canonical labels first, so a divergent nomenclature reconciles.
        """
        tset = set(self._target_canonical_labels(target_net))
        return [lbl for lbl in model_labels if lbl in tset]

    @staticmethod
    def _coverage_threshold(obs) -> float:
        """Minimum reconciliation coverage for a ``by_label`` dataset target.

        Absent ``min_coverage`` means require full coverage (``1.0``): silently fitting on a partial node subset must be an explicit opt-in.
        """
        mc = getattr(obs, "min_coverage", None)
        return 1.0 if mc is None else float(mc)

    def resolve_dataset_observations(self, active_subject: str, session=None) -> dict:
        """Resolve per-subject dataset-sourced targets for one subject.

        For each observation whose ``source`` is ``dataset.subject.<measure>``: query ``dataset.bids_root`` for the subject's matching file, of *session* where the subject has several (:func:`tvbo.specify.sources.cohort.subject_file`), load it as a Network, read ``<measure>``, and reconcile its nodes to the model network. ``reconcile: by_label`` maps each target node to the model's canonical label (alias-aware — a divergent nomenclature such as ``THALAMUS_LEFT`` for ``L_Thalamus`` still matches via the atlas ``alternateName`` crosswalk), then selects the shared labels in the model's order. Alignment is by name on both the empirical target and the simulated observable — never by row index — so a differing node count or order (or a swapped hemisphere block) cannot silently misalign the comparison. The realised coverage is logged, and falls back to requiring full coverage unless the observation sets ``min_coverage``.

        Returns ``{obs_name: xarray.DataArray}`` keyed by canonical node label on both axes, restricted to the labels shared with the model network. The model-side gather (which model nodes the shared labels are) is available via :meth:`dataset_reconcile_index` so the simulated observation selects the same sub-block.
        """
        targets = self.dataset_observation_targets
        if not targets:
            return {}
        root = self._dataset_bids_root()
        model_labels = self._resolve_model_node_labels()
        logger = logging.getLogger(__name__)
        resolved: dict = {}
        for name, measure in targets.items():
            obs = self.observations[name]
            path = self._find_subject_file(root, active_subject, getattr(obs, "query", None), session)
            target_net = _dm().Network.load(str(path))
            mat = np.asarray(target_net.matrix(measure, format="dense"))
            if mat.ndim != 2:
                raise ValueError(f"Observation '{name}': measure '{measure}' is not a 2-D matrix in {path.name}.")
            tlabels = list(target_net.node_labels)
            if self._reconcile_mode(obs) == "by_label" and model_labels:
                tcanon = self._target_canonical_labels(target_net)
                tcanon_set = set(tcanon)
                model_set = set(model_labels)
                counts = Counter(tcanon)
                dup = sorted(c for c in tcanon_set if c in model_set and counts[c] > 1)
                if dup:
                    raise ValueError(
                        f"Observation '{name}': target {path.name} maps multiple nodes "
                        f"onto the same model region(s) {dup} — ambiguous reconciliation."
                    )
                shared = [lbl for lbl in model_labels if lbl in tcanon_set]
                coverage = len(shared) / len(model_labels) if model_labels else 0.0
                logger.info(
                    "reconcile[%s] sub-%s: %d/%d model nodes matched (coverage %.3f) against %s",
                    name,
                    active_subject,
                    len(shared),
                    len(model_labels),
                    coverage,
                    path.name,
                )
                if not shared:
                    raise ValueError(
                        f"Observation '{name}': no node labels shared between the model "
                        f"network and target {path.name} (after alias reconciliation). "
                        f"Check the atlas alternateName crosswalk."
                    )
                threshold = self._coverage_threshold(obs)
                if coverage < threshold:
                    unmatched = [lbl for lbl in model_labels if lbl not in tcanon_set]
                    raise ValueError(
                        f"Observation '{name}': reconciliation coverage {coverage:.3f} "
                        f"< required {threshold:.3f} for {path.name}. "
                        f"{len(unmatched)} model node(s) unmatched, e.g. {unmatched[:5]}. "
                        f"Set observation.min_coverage to accept a partial subset."
                    )
                da = xr.DataArray(
                    mat,
                    dims=("node_i", "node_j"),
                    coords={"node_i": tcanon, "node_j": tcanon},
                )
                da = da.sel(node_i=shared, node_j=shared)
            else:
                da = xr.DataArray(
                    mat,
                    dims=("node_i", "node_j"),
                    coords={"node_i": tlabels, "node_j": tlabels},
                )
            resolved[name] = da
        return resolved

    def dataset_on_device(self) -> bool:
        """True when the cohort's per-subject fits run as one on-device vmap batch.

        Driven by ``dataset.batch_mode == on_device`` (default ``fan_out`` keeps the per-subject workflow fan-out). Only meaningful when the experiment actually has a per-subject dataset-sourced target to batch over.
        """
        ds = getattr(self, "dataset", None)
        if ds is None:
            return False
        mode = getattr(ds, "batch_mode", None)
        mode = getattr(mode, "value", mode)  # enum -> str
        return str(mode) == "on_device" and bool(self.dataset_observation_targets)

    def dataset_batch_size(self):
        """Subjects per on-device batch (``dataset.batch_size``), or ``None`` for auto.

        Bounds how many subjects the cohort driver holds in one vectorised batch, so a large cohort is chunked in-process instead of vmapped all at once. ``None`` lets the driver size the batch against the working-memory budget (as for exploration ``n_parallel: auto``). Only meaningful on-device.
        """
        ds = getattr(self, "dataset", None)
        bs = getattr(ds, "batch_size", None) if ds is not None else None
        return int(bs) if bs is not None else None

    def resolve_dataset_observations_batched(self, subjects: list = None):
        """Resolve every cohort subject's dataset target and stack over subjects.

        Returns ``({obs_name: ndarray (n_subjects, ...)}, subject_ids)``. Each subject is reconciled by :meth:`resolve_dataset_observations`, so the per-subject arrays already share one node-label set (identical across the cohort) and stack cleanly along a leading subject axis. This batched target feeds the on-device ``jax.vmap`` cohort driver; the shared network stays in the model closure, only these per-subject targets vary per lane.
        """
        subjects = subjects if subjects is not None else self.dataset_subject_ids()
        if not subjects:
            return {}, []
        per_subject = [self.resolve_dataset_observations(s) for s in subjects]
        names = list(per_subject[0].keys())
        batched = {name: np.stack([np.asarray(ps[name].values) for ps in per_subject], axis=0) for name in names}
        return batched, list(subjects)

    def dataset_reconcile_index(self, shared_labels: list, model_labels: list = None) -> np.ndarray:
        """Indices into the model network's nodes for *shared_labels* (keyed).

        The simulated observation selects this sub-block so it aligns, label for label, with a ``by_label``-reconciled empirical target. Pass *model_labels* to avoid re-resolving them.
        """
        model_labels = model_labels if model_labels is not None else self._resolve_model_node_labels()
        pos = {lbl: i for i, lbl in enumerate(model_labels)}
        return np.array([pos[lbl] for lbl in shared_labels], dtype=int)

    def dataset_reconcile_indices(self) -> dict:
        """Model-side gather index for each ``by_label`` dataset target (keyed).

        For every observation sourced from ``dataset.subject.<measure>`` with ``reconcile: by_label``, returns the positions of the shared node labels within the model network's node order — derived from the labels, never from position. The shared label set is identical across the cohort, so it is resolved once, reading only the node labels of one file and not its matrix: the running subject's, of the running session when there is one, and the first cohort subject's when no subject runs. Codegen uses this to gather the simulated observable onto the same shared labels as the reconciled empirical target before comparing them. Returns ``{}`` (no gather) when nothing is dataset-sourced or that file is not there; every other error, a model network whose atlas the registry refuses among them, raises.
        """
        targets = self.dataset_observation_targets
        subjects = self.dataset_subject_ids() if targets else []
        if not subjects:
            return {}
        root = self._dataset_bids_root()
        model_labels = self._resolve_model_node_labels()
        session = getattr(self, "_active_session", None)
        subject = getattr(self, "_active_subject", None) or subjects[0]
        out: dict = {}
        for name in targets:
            obs = self.observations[name]
            if self._reconcile_mode(obs) != "by_label":
                continue
            try:
                target = _dm().Network.load(str(self._find_subject_file(root, subject, getattr(obs, "query", None), session)))
            except FileNotFoundError:
                return {}
            out[name] = self.dataset_reconcile_index(self._shared_labels(model_labels, target), model_labels).tolist()
        return out

    def dataset_subject_ids(self) -> list:
        """Enumerate the cohort for the per-subject workflow fan-out: the dataset's subjects, narrowed to those its network can be built for.

        An explicit list wins (a curated subset): ``dataset.subjects``, or the file ``dataset.subjects_file`` names. Otherwise the subjects are discovered by querying ``dataset.bids_root`` with the first dataset-sourced observation's ``query`` — the same filter that resolves each shard's target, so discovery and resolution never diverge. An experiment that reads a cohort keeps only the members of every such cohort (:meth:`subject_selection`). Returns subject IDs without the ``sub-`` prefix; empty when the experiment has no dataset-sourced observation.
        """
        return list(self.subject_selection()["subjects"])

    def subject_selection(self) -> dict:
        """The per-subject fan-out and how it was reached, as ``{"dataset": n, "cohorts": {id: n_members}, "subjects": [...], "excluded": [...]}``.

        The dataset's subjects are kept in the dataset's order where they belong to every cohort a reference of the experiment reads the running subject's own member of (:meth:`per_subject_cohorts`: a network layer, a sourced parameter, a stimulus recording or a builder argument that pins no member), since a subject outside one has nothing to read there. ``cohorts`` is empty, and nothing is excluded, for an experiment that reads no cohort per subject. The selection is held with the dataset's subjects and each cohort's members it was reached from, and reached again only when one of them differs, so the restriction is logged once per fan-out. A workflow plan carries it, so it is stated wherever the fan-out is.
        """
        listed = self._dataset_subjects()
        cohort_ids = self.per_subject_cohorts() if listed else []
        context = self._reference_context() if cohort_ids else {}
        datasets = context.get("datasets", [])
        members = {
            c: tuple(_cohort.cohort_members(*_cohort.find_cohort(datasets, c), context.get("source_dir"))) for c in cohort_ids
        }
        reached_from = (tuple(listed), tuple(members.items()))
        cached = getattr(self, "_subject_selection", None)
        if cached is not None and cached[0] == reached_from:
            return cached[1]
        member_sets = [set(m) for m in members.values()]
        subjects = [s for s in listed if all(s in m for m in member_sets)]
        kept = set(subjects)
        selection = {
            "dataset": len(listed),
            "cohorts": {c: len(m) for c, m in members.items()},
            "subjects": subjects,
            "excluded": [s for s in listed if s not in kept],
        }
        if members:
            logging.getLogger(__name__).info(
                "experiment %s fans over %s", getattr(self, "id", None), _cohort.describe_selection(selection)
            )
        self._subject_selection = (reached_from, selection)
        return selection

    def _dataset_subjects(self) -> list:
        """The dataset's own subjects, before any cohort narrows them (:meth:`dataset_subject_ids`). Discovered subjects are held with the root and query they were found under, so the tree is listed once for each."""
        ds = getattr(self, "dataset", None)
        if ds is None:
            return []
        listed = _cohort.dataset_subjects(ds, self._reference_context()["source_dir"])
        if listed:
            return list(listed)
        targets = self.dataset_observation_targets
        root = getattr(ds, "bids_root", None)
        if not targets or not root:
            return []
        query = getattr(self.observations[next(iter(targets))], "query", None)
        ents, suffix = self._bids_query_dict(query)
        tree = self._dataset_bids_root()
        found_under = (str(tree), tuple(sorted(ents.items())), suffix)
        cached = getattr(self, "_subject_ids_from_query", None)
        if cached is not None and cached[0] == found_under:
            return cached[1]
        files = _cohort.subject_sidecars(tree)
        found = sorted({s for s, _ in self._match_subject_files(files, ents, suffix)})
        self._subject_ids_from_query = (found_under, found)
        return found

    @staticmethod
    def _sidecar_companions(sidecar: Path) -> list:
        """Data files a network sidecar references, resolved next to the sidecar.

        A per-subject FC file is a YAML sidecar plus its payload (``data_file``, an HDF5 matrix); some networks instead reference ``nodes``/``edges`` tables or an ``edge_matrix_files`` map, and a network saved with CSV companions names a CSV per array on the records of what they hold (:func:`~tvbo.specify.sources.matrix_io.csv_links`). Return every companion the sidecar points at, once, so a bundle copies the sidecar together with the bytes it needs — nothing more.
        """
        import yaml

        from tvbo.specify.sources.matrix_io import csv_links

        try:
            meta = yaml.safe_load(sidecar.read_text(encoding="utf-8")) or {}
        except Exception:
            return []
        if not isinstance(meta, dict):  # a malformed (non-mapping) sidecar has no companions
            return []
        refs: list = []
        for key in ("data_file", "nodes", "edges"):
            v = meta.get(key)
            if isinstance(v, str):
                refs.append(v)
        emf = meta.get("edge_matrix_files")
        if isinstance(emf, dict):
            refs += [v for v in emf.values() if isinstance(v, str)]
        elif isinstance(emf, list):
            for v in emf:
                path = v.get("path") if isinstance(v, dict) else v
                if isinstance(path, str) and path:
                    refs.append(path)
        refs += [link["file"] for link in csv_links(meta).values()]
        return [sidecar.parent / r for r in dict.fromkeys(refs)]

    def dataset_bundle_files(self, entity_overrides: dict | None = None) -> dict:
        """Per subject, the source file(s) a self-contained kit must carry.

        For each dataset-sourced observation, resolve the subject's matching sidecar under ``dataset.bids_root`` and pair it with the payload(s) it references, so a workflow kit can bundle exactly the empirical targets its fan-out consumes and drop its dependence on a machine-specific data tree. Each file the experiment's ``cohort`` references read travels the same way (:meth:`reference_cohort_files`), with or without a dataset target beside it, filed under the member it is read for: the running subject for a reference that follows the run, the named members for a pinned one, and every member for a run with no subject, which reads the whole cohort. *entity_overrides* pins or tightens the BIDS entities used for selection (e.g. ``{'atlas': 'HCPMMP1', 'suffix': 'relmat'}``) — the exact variant is chosen when a subject directory holds several. ``suffix`` overrides the trailing filename component; every other key overrides a ``key-value`` entity. The overrides disambiguate among the variants a subject already has; the cohort itself is still enumerated by the observation's own query (:meth:`dataset_subject_ids`).

        Returns ``{subject_id: [sidecar, payload, …]}`` (existing files, de-duplicated in first-seen order) for every subject a file is carried for, the fan-out's first; empty when the experiment has neither a dataset target nor a cohort reference. A pinned member the experiment does not fan over raises: a kit's dataset lists exactly the subjects its experiment runs, and a cohort's members have to be among a dataset's listed subjects.
        """
        targets = self.dataset_observation_targets
        if not targets and not self.referenced_cohorts():
            return {}
        root = self._dataset_bids_root() if targets else None
        overrides = dict(entity_overrides or {})
        suffix_override = overrides.pop("suffix", None)
        fan_out = self.dataset_subject_ids()
        picked: dict = {subject: [] for subject in fan_out}
        for subject in fan_out or [None]:
            for name in targets if subject is not None else ():
                obs = self.observations[name]
                ents, suffix = self._bids_query_dict(getattr(obs, "query", None))
                ents = {**ents, **overrides}
                if suffix_override is not None:
                    suffix = suffix_override
                sidecar = self._find_subject_file_by_entities(root, subject, ents, suffix)
                picked[subject] += [sidecar, *self._sidecar_companions(sidecar)]
            for member, sidecars in self.reference_cohort_files(subject).items():
                for sidecar in sidecars:
                    picked.setdefault(member, []).extend([sidecar, *self._sidecar_companions(sidecar)])
        outside = [f"sub-{m}" for m in picked if m not in fan_out] if fan_out else []
        if outside:
            raise ValueError(
                f"experiment {getattr(self, 'id', None)!r} reads {', '.join(outside)} through a reference pinned to it and does not fan over it. "
                "A kit's dataset lists exactly the subjects its experiment runs, and a cohort's members have to be among them, so this kit cannot declare the pinned member."
            )
        out: dict = {}
        for subject, files in picked.items():
            unique = list(dict.fromkeys(files))
            for f in unique:
                if not f.exists():
                    # A referenced payload absent from the tree would bundle a sidecar without its data — surface it now, not as a load failure on a node.
                    raise FileNotFoundError(
                        f"sub-{subject}: dataset target references {f.name}, absent under "
                        f"{f.parent} — the source tree is incomplete."
                    )
            if unique:
                out[subject] = unique
        return out

    def reference_cohort_files(self, subject=None) -> dict:
        """``{member: [sidecar, …]}``: the files the experiment's ``cohort`` references (:meth:`declared_references`) read in a run of *subject*, one per distinct file, each found under its cohort's dataset by the reference's ``query`` and filed under the member it is read for (:func:`tvbo.specify.sources.cohort.members_read`)."""
        context = self._reference_context()
        files: dict = {}
        for ref in self.declared_references():
            if not getattr(ref, "cohort", None):
                continue
            dataset, _ = _cohort.find_cohort(context["datasets"], ref.cohort)
            root = _cohort.dataset_root(dataset, context["source_dir"])
            entities = _cohort.query_entities(getattr(ref, "query", None))
            for member in _cohort.members_read(ref, context["datasets"], subject, context["source_dir"])[0]:
                path = _cohort.subject_file(root, member, *entities)
                held = files.setdefault(member, [])
                if path not in held:
                    held.append(path)
        return files

    def bundled_cohorts(self) -> list:
        """The cohorts the experiment's references name, as the experiment's own dataset declares them in a kit that bundles their members' files.

        A kit carries no study, so each cohort moves into the dataset the frozen experiment keeps, holding only the members the kit's runs read (:func:`tvbo.specify.sources.cohort.members_read`, over the fan-out's subjects or the one run that has none), since only their files travel, in the order they are first read. Its description records how the study's cohort admits its members, when it does not type them (:func:`tvbo.specify.sources.cohort.admission`), and how many it has. The members are typed on the returned record whichever way the study states them; a kit writes those the study keeps in a file or admits by a rule to a file of its own (:func:`tvbo.specify.sources.cohort.lists_from_file`). Empty for an experiment that reads no cohort.
        """
        context = self._reference_context()
        datasets, source_dir = context["datasets"], context["source_dir"]
        read: dict = {}
        references = self.declared_references()
        for subject in self.dataset_subject_ids() or [None]:
            for ref in references:
                if getattr(ref, "cohort", None):
                    read.setdefault(str(ref.cohort), {}).update(
                        dict.fromkeys(_cohort.members_read(ref, datasets, subject, source_dir)[0])
                    )
        cohorts = []
        for cohort_id, members in read.items():
            dataset, declared = _cohort.find_cohort(datasets, cohort_id)
            n_members = len(_cohort.cohort_members(dataset, declared, source_dir))
            note = f"Bundled into this kit: the {len(members)} of its {n_members} members the experiment reads."
            admitted = _cohort.admission(dataset, declared)
            if admitted:
                note = f"Admitted in the study as {admitted}. {note}"
            description = getattr(declared, "description", None)
            cohorts.append(
                _dm().Cohort(
                    cohort_id=cohort_id,
                    label=getattr(declared, "label", None),
                    description=f"{description} {note}" if description else note,
                    members=list(members),
                )
            )
        return cohorts
