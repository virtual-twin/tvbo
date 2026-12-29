"""Plans a run for a workflow engine and writes it as a kit.

`tvbo.run.workflow.planner` says which axes of a sweep the backend vectorises itself and which the engine fans out into jobs, and with it how many jobs there are and what each asks for. It reads what a backend batches from the record of its tool (`tvbo.specify.datamodel.Backend`), so one study plans differently on another backend. `tvbo.run.workflow.kit` writes the plan as a Slurm, Snakemake or Nextflow kit and starts it. ``tvbo run --shard`` and ``--limit`` read the sweep axes too, to tell whether the backend can cut a run in process.
"""
