"""The workflow engines a kit is written for."""

from __future__ import annotations

from typing import NamedTuple


class Engine(NamedTuple):
    """A workflow engine: the file its kit is recognised by, the command that starts it, and which of the options that shape a submission it acts on."""

    artefact: str
    launcher: str
    options: frozenset[str] = frozenset()


ENGINES = {
    "slurm": Engine("run.sbatch", "sbatch", frozenset({"array", "array_throttle"})),
    "snakemake": Engine("Snakefile", "snakemake", frozenset({"profile", "cores", "code_source", "experiment"})),
    "nextflow": Engine("main.nf", "nextflow", frozenset({"code_source"})),
}
"""Every engine by the name a ``workflow`` block and the CLI give it."""
