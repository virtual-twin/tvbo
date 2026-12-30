"""Which axes of a sweep a workflow fans out into jobs and which stay inside one."""

from __future__ import annotations

from typing import Any

from tvbo.run.axes import SUBJECT_AXIS, SweepAxis
from tvbo.run.workflow.config import engine_resources
from tvbo.specify.elaboration.features import effective_backend, refuse_unoffered_method, refuse_unperformed


def refuse_whole_run_placement(
    experiment, whole_run: list[SweepAxis], workflow: list[SweepAxis], engine: str, vectorize: set, backend: str | None
) -> None:
    """Raise where the cells of an exploration whose every cell is a whole run (*whole_run*) cannot be fanned out and gathered into the experiment's one container: an axis that sets ``execution.backend`` (:func:`tvbo.run.cells.axis_setting`) beside a *backend* asked for every cell, an axis that sets ``execution.accelerator`` in a Nextflow kit, whose process states one set of directives for every task, an axis of theirs named in ``distribute.vectorize`` (by parameter or short name), another axis fanned beside them (*workflow*: a dataset's subjects, or a plain sweep), which the gather of whole-run cells does not place, or an engine whose kit has no gather for them (Slurm; ``tvbo run`` and a Snakemake or Nextflow kit gather)."""
    from tvbo.run.cells import axis_setting

    eid = getattr(experiment, "id", None)
    axes = ", ".join(ax.parameter for ax in whole_run)
    if backend and (setting := axis_setting([ax.parameter for ax in whole_run], ("execution", "backend"))):
        raise ValueError(
            f"Experiment {eid!r} sweeps execution.backend over whole runs on its axis {setting!r} (`each_cell: run`), and --backend {backend} would run every cell on one backend. Drop --backend; each cell runs on the backend it sets."
        )
    if engine == "nextflow" and (setting := axis_setting([ax.parameter for ax in whole_run], ("execution", "accelerator"))):
        raise ValueError(
            f"Experiment {eid!r} sweeps execution.accelerator over whole runs on its axis {setting!r} (`each_cell: run`), and a Nextflow process states one set of directives for every task, so it cannot ask for a GPU for some cells and none for others. Emit it with `tvbo workflow snakemake`, whose jobs each take the resources their own cell asks for, or split the experiment by accelerator."
        )
    named = [ax.parameter for ax in whole_run if ax.parameter in vectorize or ax.name in vectorize]
    if named:
        raise ValueError(
            f"Experiment {eid!r}: axis {', '.join(named)} is in distribute.vectorize, and every cell of its exploration is a whole run (`each_cell: run`), which no backend vectorises. Drop it from distribute.vectorize; the cells are fanned out as jobs."
        )
    beside = [ax.parameter for ax in workflow if not ax.whole_run]
    if SUBJECT_AXIS in beside:
        raise ValueError(
            f"Experiment {eid!r} fans over its dataset's subjects and over the whole-run cells of {axes} (`each_cell: run`), and only the cells are gathered. Run the subjects as their own experiments."
        )
    if beside:
        raise ValueError(
            f"Experiment {eid!r} fans {', '.join(beside)} out as jobs beside the whole-run cells of {axes} (`each_cell: run`), and the gather places whole-run cells only. Vectorise {', '.join(beside)} (distribute.vectorize) so that each cell sweeps it, or declare it in the exploration whose cells are whole runs."
        )
    if engine == "slurm":
        raise ValueError(
            f"Experiment {eid!r}: the slurm kit has no gather for the whole-run cells of {axes} (`each_cell: run`), so it would leave one container per cell. Emit it with `tvbo workflow snakemake` or `tvbo workflow nextflow`, or run it with `tvbo run`."
        )


def place_axes(axes: list[SweepAxis], distribute: dict[str, Any], backend=None) -> tuple[list[SweepAxis], list[SweepAxis]]:
    """The *axes* a run keeps inside one job and those it fans out into jobs, ``(vectorize, workflow)``, as *distribute* places them.

    An axis ``distribute.vectorize`` or ``distribute.workflow`` names, by its parameter or by its name, goes there; any other goes where ``by`` puts it, ``workflow`` fanning it out and ``auto`` keeping it inside a job wherever *backend* can vectorize its kind, which without a backend is every kind. An axis built with its placement, such as the subject fan-out, keeps it.

    Raises:
        ValueError: An axis both lists name, or one ``distribute.vectorize`` names whose kind *backend* cannot vectorize.
    """
    explicit_vec = set(distribute.get("vectorize") or [])
    explicit_wf = set(distribute.get("workflow") or [])
    by = (distribute.get("by") or "auto").lower()

    def _can_vectorize(ax) -> bool:
        return backend is None or backend.can_vectorize(ax.kind)

    vectorize: list[SweepAxis] = []
    workflow: list[SweepAxis] = []
    for ax in axes:
        if ax.placement in ("workflow", "vectorize"):
            (workflow if ax.placement == "workflow" else vectorize).append(ax)
            continue
        forced_vec = ax.parameter in explicit_vec or ax.name in explicit_vec
        forced_wf = ax.parameter in explicit_wf or ax.name in explicit_wf
        if forced_vec and forced_wf:
            raise ValueError(f"Axis {ax.parameter!r} is in both distribute.vectorize and distribute.workflow.")
        if forced_vec and not _can_vectorize(ax):
            raise ValueError(
                f"Backend {backend.key!r} cannot vectorize axis kind {ax.kind!r} (parameter {ax.parameter!r}). Drop it from distribute.vectorize or pick a different backend."
            )
        fanned = forced_wf or (not forced_vec and (by == "workflow" or not _can_vectorize(ax)))
        placement = "workflow" if fanned else "vectorize"
        (workflow if fanned else vectorize).append(SweepAxis(**{**ax.__dict__, "placement": placement}))
    return vectorize, workflow


def read_cells(
    experiment, spec: dict[str, Any], engine: str, axes: list[SweepAxis], backend: str | None
) -> tuple[tuple | None, list]:
    """Build each whole-run cell of *experiment* once (:func:`tvbo.run.cells.built_cells`), so every cell is built before a kit is emitted, and keep of it only what the kit reads, each copy dropped once read: ``(wildcard, {label: block})`` where an axis among *axes* sets the cells' ``execution.accelerator``, the wildcard of the axis that decides it (:func:`tvbo.run.cells.axis_setting`), an axis over the whole ``execution`` record among them, and for each of its labels as a kit spells it (:func:`tvbo.run.cells.label_text`) the block of *engine* under the workflow *spec* (:func:`engine_resources`) the cell built there takes, else ``None``; and, where an axis can change the network (:func:`tvbo.run.cells.reaches_network`), ``(pins, network)`` for each cell, the network it builds (:func:`tvbo.run.cells.built_network`), which the kit compares with the one its frozen spec builds (:func:`tvbo.run.cells.refuse_kit_cells`), after reading the network the experiment builds pinned at no cell (:func:`tvbo.run.cells.unpinned_network`), else none.

    Raises:
        ValueError: A cell cannot be built or read, or declares a method that *backend*, or without one the backend the cell itself resolves, does not integrate by (:func:`tvbo.specify.elaboration.features.refuse_unoffered_method`), naming it, a cell declares what that backend leaves out (:func:`tvbo.specify.elaboration.features.refuse_unperformed`), or the network an axis can change cannot be read.
    """
    from tvbo.run.cells import axis_setting, built_cells, built_network, label_text, reaches_network, unpinned_network

    named = {ax.parameter: ax for ax in axes}
    deciding = named.get(axis_setting(named, ("execution", "accelerator")))
    reaching = [p for p in named if reaches_network(experiment, p)]
    if reaching:
        unpinned_network(experiment, reaching[0])

    def read(run):
        ran_by = effective_backend(run, backend)
        refuse_unoffered_method(run, ran_by)
        refuse_unperformed(run, ran_by)
        return engine_resources(spec, engine, run) if deciding else None, built_network(run) if reaching else None

    blocks, networks = {}, []
    for pins, (block, network) in built_cells(experiment, read):
        if deciding:
            blocks[label_text(dict(pins)[deciding.parameter])] = block
        if reaching:
            networks.append((pins, network))
    return ((deciding.name, blocks) if deciding else None), networks
