#  report.py
#
# Created on Mon Aug 07 2023
# Author: Leon K. Martin
#
# Copyright (c) 2023 Charité Universitätsmedizin Berlin
#

"""Report Module.

This module provides utilities for generating reports related to model parameters and configurations.

.. moduleauthor:: Leon K. Martin

Functions:
----------
"""

from pathlib import Path
from typing import NamedTuple

# ── The replication-report toolkit ────────────────────────────────────────── Every replication report does the same handful of things: format a number that may not have been computed, open a result or analysis container, read a value off the recipe, embed a figure with the published original beside it, caption it from the recipe's own metadata, and score the run against the targets written before it. Those live here, once, so a report holds only what is specific to its study -- its metrics -- and ten reports cannot drift apart on the parts they share.


# ── Report cell formatters ────────────────────────────────────────────────── Shared by the model / experiment / coupling report templates so the table building lives here (the adapter) rather than being duplicated in each Mako.


# References #


class RecordReport(NamedTuple):
    """The template of the report of one class of record, the name it reads the record by, and its options with their defaults."""

    template: str
    name: str
    options: dict


REPORTS = {
    "Dynamics": RecordReport(
        "tvbo-report-model.md.mako",
        "model",
        {"derivative_notation": "dot", "baseline": None, "citeformat": None, "reorder": False},
    ),
    "Coupling": RecordReport(
        "tvbo-report-coupling.md.mako",
        "coupling",
        {"parameters": True, "decomposition": True, "equations": None, "inputs": (), "reorder": False},
    ),
    "SimulationExperiment": RecordReport(
        "tvbo-report-experiment.md.mako",
        "experiment",
        {"derivative_notation": "dot", "mul_symbol": None, "reorder": False},
    ),
}
"""The report of each class of record that has one, an experiment read elaborated, as it runs. The options:

- ``derivative_notation``: ``dot`` for $\\dot{x}$, anything else for $dx/dt$;
- ``mul_symbol``: how a product is written, by juxtaposition for None, else a symbol [`latex`](latex.qmd#tvbo.specify.equations.latex.latex) takes (``dot``, ``times``, ``*``);
- ``reorder``: the terms of an equation in SymPy's canonical order rather than as the recipe writes them (`equation_latex`);
- ``baseline``: another model, relative to which only what is new or changed is listed;
- ``citeformat``: ``quarto`` for ``@key`` citations in the text, to be resolved by the document around the report, None for a list of references at its end;
- ``parameters``: whether a coupling lists its parameters, which a host report that lists them with the model's leaves out;
- ``decomposition``: whether a coupling prints its pre- and post-synaptic terms and the states they read apart, also where its whole equation is known;
- ``equations``: the `Equations` of a host report, which numbers the coupling's equation with its own;
- ``inputs``: the model inputs the coupling feeds, which name its equation (`coupling_latex`).
"""


def record_report(record, format: str = "markdown", outputfile=None, **options) -> str:
    """The report of *record*, a model, a coupling or an experiment, as Markdown with *options* (`REPORTS`), also written to *outputfile*, as a PDF where *format* is ``pdf`` or the name ends in it.

    Raises:
        ValueError: *record* has no report or none that takes one of *options*, or *format* is neither ``markdown`` nor ``pdf``.
    """
    from tvbo.common import templates
    from tvbo.generate.parts import kind_of

    kind = kind_of(record)
    if kind not in REPORTS:
        raise ValueError(f"a {kind} has no report of its own; {', '.join(REPORTS)} have.")
    if format.lower() not in ("markdown", "md", "pdf"):
        raise ValueError(f"format must be one of: markdown, pdf, and not {format!r}")
    template, name, defaults = REPORTS[kind]
    if unknown := sorted(set(options) - set(defaults)):
        raise ValueError(f"the report of a {kind} takes {', '.join(defaults)}, and not {', '.join(unknown)}.")
    read = record.elaborate() if kind == "SimulationExperiment" else record
    text = templates.render(template, **{name: read, **defaults, **options})
    if outputfile and (format.lower() == "pdf" or Path(outputfile).suffix.lower() == ".pdf"):
        to_pdf(text, str(outputfile))
    elif outputfile:
        Path(outputfile).write_text(text, encoding="utf-8")
    return text


def to_pdf(render, outputfile):
    """Convert Markdown text to a PDF file via pandoc.

    Uses `pypandoc` with the `xelatex` PDF engine and a 3.5 cm page margin to render the given Markdown source and write the result to disk.

    Args:
        render: Markdown-formatted source text to convert.
        outputfile: Path where the generated PDF is written.
    """
    import pypandoc

    pypandoc.convert_text(
        render,
        "pdf",
        format="md",
        outputfile=outputfile,
        extra_args=["--pdf-engine=xelatex", "-V", "geometry:margin=3.5cm"],
    )
