"""The workflow engines a kit is written for."""

from __future__ import annotations

from typing import NamedTuple


class Engine(NamedTuple):
    """A workflow engine: the file its kit is recognised by and the command that starts it."""

    artefact: str
    launcher: str


ENGINES = {
    "slurm": Engine("run.sbatch", "sbatch"),
    "snakemake": Engine("Snakefile", "snakemake"),
    "nextflow": Engine("main.nf", "nextflow"),
}
"""Every engine by the name a ``workflow`` block and the CLI give it."""
