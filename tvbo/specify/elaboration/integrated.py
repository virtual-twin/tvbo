"""An elaborated experiment in the form one backend integrates."""

from __future__ import annotations


def as_integrated(experiment, backend: str):
    """The elaborated *experiment* as *backend* integrates it, for a render and a run alike: its subnetworks lowered (`tvbo.specify.elaboration.multiscale.lower`) and, where the backend lists no `Stimuli`, its stimuli written into the models (`write_out_stimuli`); the same object where there is nothing to write.

    Raises:
        NotImplementedError: What is left needs a capability the backend does not list (`refuse_unsupported`), or a run exploration one program would have to evaluate (`tvbo.run.cells.refuse_unexpanded_run_cells`).
    """
    from tvbo.classes.software import Backend
    from tvbo.specify.elaboration.multiscale import lower
    from tvbo.run.cells import refuse_unexpanded_run_cells
    from tvbo.specify.elaboration.features import refuse_unsupported
    from tvbo.specify.elaboration.stimuli import write_out_stimuli

    experiment = lower(experiment)
    declared = Backend.find(backend)
    if declared is not None and declared.integrates and "Stimuli" not in declared.supports:
        experiment = write_out_stimuli(experiment)
    refuse_unsupported(experiment, backend)
    refuse_unexpanded_run_cells(experiment)
    return experiment
