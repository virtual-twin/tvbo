"""Built-in export-format registrations.

Importing this module populates :mod:`tvbo.generate.formats` with every backend that ships with TVBO. Third-party packages can register their own formats the same way (preferably in their own module's import-time code).

Each renderer is a thin closure ``(experiment, **kwargs) -> str``. Heavy adapter imports happen *inside* the closure so that simply listing formats does not pull in optional dependencies (Mako templates, NeuroML, …).
"""

from __future__ import annotations

from importlib import import_module

from tvbo.generate.formats.registry import ExportFormat, Renderer, register

# Serialisation (LinkML YAML / openMINDS JSON-LD of recorded runs)


def _render_yaml(record, **options) -> str:
    return record.to_yaml(**options)


def _render_pyrates_yaml(exp) -> str:
    from tvbo.generate.backends.pyrates.circuit import circuit_yaml

    return circuit_yaml(exp)


def _render_openminds(exp, outputfile=None, results=None, subject_details=False, **kw) -> str:
    import json

    from tvbo.share.openminds import to_openminds

    return json.dumps(to_openminds(exp, outputfile, results, subject_details), indent=kw.get("indent", 2))


def _shared(target: str) -> Renderer:
    """The renderer that calls *target*, a function of :mod:`tvbo.share` written as ``module:function``, imported when it is called."""
    module, function = target.split(":")
    return lambda record: getattr(import_module(f"tvbo.share.{module}"), function)(record)


def _import_openminds(path):
    from tvbo.share.openminds import load_openminds

    return load_openminds(path)


# Reports (markdown / pdf)


def _render_markdown(exp, **kw) -> str:
    return exp.report(format="markdown", **kw)


def _render_pdf(exp, **kw) -> str:
    # report() writes the PDF to *outputfile*; return value is the path/empty
    return exp.report(format="pdf", **kw) or ""


# Programs


def _through(adapter: str, **options) -> Renderer:
    """The renderer that writes an experiment through *adapter*, a class of `tvbo.generate.backends` given as ``<module>:<class>`` and imported by the first render, with *options* where the caller gives none."""
    module, name = adapter.split(":")

    def render(exp, **kwargs) -> str:
        return getattr(import_module(f"tvbo.generate.backends.{module}"), name)(exp).render(**{**options, **kwargs})

    return render


# Registration

_BUILTINS = [
    # serialisation
    ExportFormat(
        "yaml",
        "TVBO YAML",
        ".yaml",
        "application/yaml",
        _render_yaml,
        aliases=("tvbo", "tvbo-yaml"),
        supports_with_data=True,
        integrates=False,
    ),
    # No language: `to_yaml(filepath=...)` writes the file, so normalising would diverge.
    ExportFormat("pyrates-yaml", "PyRates YAML", ".yaml", "application/yaml", _render_pyrates_yaml, aliases=("pyrates_yaml",)),
    ExportFormat(
        "openminds",
        "openMINDS JSON-LD",
        ".jsonld",
        "application/ld+json",
        _render_openminds,
        aliases=("jsonld", "json-ld"),
        description="openMINDS v5.0 graph of the experiment's recorded runs; needs a run recorded by `tvbo run` and the openminds extra.",
        importer=_import_openminds,
        writes_file=True,
        options=("results", "subject_details"),
        integrates=False,
    ),
    # reports
    ExportFormat(
        "markdown",
        "Markdown report",
        ".md",
        "text/markdown",
        _render_markdown,
        aliases=("md", "report"),
        integrates=False,
    ),
    ExportFormat("pdf", "PDF report", ".pdf", "application/pdf", _render_pdf, writes_file=True, integrates=False),
    # standards
    ExportFormat(
        "neuroml",
        "NeuroML (standard IRI components)",
        ".nml",
        "application/xml",
        _through("neuroml.adapter:NeuroMLAdapter", use_standard_types=True),
        aliases=("nml",),
        language="xml",
        states_method=False,
    ),
    ExportFormat(
        "lems",
        "LEMS (custom components)",
        ".xml",
        "application/xml",
        _through("neuroml.adapter:NeuroMLAdapter"),
        language="xml",
        states_method=False,
    ),
    # a scientific argument
    ExportFormat(
        "mermaid",
        "Argument map (Mermaid)",
        ".mmd",
        "text/vnd.mermaid",
        _shared("argument_map:mermaid"),
        description="The map of a ScientificArgument: what supports and what challenges each entry.",
        integrates=False,
        record="ScientificArgument",
    ),
    ExportFormat(
        "micropublication",
        "Micropublication (RDF)",
        ".ttl",
        "text/turtle",
        _shared("argument:to_micropublication"),
        aliases=("mp",),
        description="A ScientificArgument in the Micropublications vocabulary, in Turtle.",
        integrates=False,
        record="ScientificArgument",
    ),
    ExportFormat(
        "aif",
        "Argument Interchange Format (RDF)",
        ".ttl",
        "text/turtle",
        _shared("argument:to_aif"),
        description="A ScientificArgument in the Argument Interchange Format, in Turtle.",
        integrates=False,
        record="ScientificArgument",
    ),
    # code: python
    ExportFormat("tvb", "TVB Python", ".py", "text/x-python", _through("tvb.adapter:TvbAdapter"), language="python"),
    ExportFormat(
        "tvboptim",
        "tvboptim Python",
        ".py",
        "text/x-python",
        _through("tvboptim.adapter:TvboptimAdapter"),
        aliases=("tvb-optim",),
        language="python",
    ),
    ExportFormat(
        "jax",
        "JAX Python",
        ".py",
        "text/x-python",
        _through("jax.adapter:JaxAdapter"),
        aliases=("autodiff",),
        language="python",
    ),
    ExportFormat(
        "pde",
        "PDE-FEM Python",
        ".py",
        "text/x-python",
        _through("pde.adapter:PdeAdapter"),
        aliases=("pde-fem", "pde-python"),
        language="python",
    ),
    ExportFormat(
        "pyrates", "PyRates Python", ".py", "text/x-python", _through("pyrates.adapter:PyRatesAdapter"), language="python"
    ),
    ExportFormat(
        "brian2",
        "Brian2 Python (spiking)",
        ".py",
        "text/x-python",
        _through("brian2.adapter:Brian2Adapter"),
        aliases=("brian",),
        language="python",
    ),
    # code: julia
    ExportFormat(
        "julia",
        "Julia (DifferentialEquations.jl)",
        ".jl",
        "text/plain",
        _through("julia.diffeq:DiffEqAdapter"),
        aliases=("diffeq", "differentialequations"),
        language="julia",
    ),
    ExportFormat(
        "networkdynamics",
        "NetworkDynamics.jl",
        ".jl",
        "text/plain",
        _through("networkdynamics.adapter:NetworkDynamicsAdapter"),
        aliases=("nd", "networkdynamics.jl"),
        language="julia",
    ),
    ExportFormat(
        "modelingtoolkit",
        "ModelingToolkit.jl",
        ".jl",
        "text/plain",
        _through("modelingtoolkit.adapter:ModelingToolkitAdapter"),
        aliases=("mtk", "modelingtoolkit.jl"),
        language="julia",
    ),
    ExportFormat(
        "bifurcationkit",
        "BifurcationKit.jl",
        ".jl",
        "text/plain",
        _through("bifurcationkit.adapter:BifurcationKitAdapter"),
        aliases=("bifurcationkit.jl", "bifurcation", "bifurcation-julia"),
        language="julia",
    ),
    ExportFormat(
        "pyrates-bifurcation",
        "PyRates / AUTO-07p bifurcation",
        ".py",
        "text/x-python",
        _through("pyrates.bifurcation:PyRatesBifurcationAdapter"),
        aliases=("pyrates-bif", "pycobi", "bifurcation-pyrates"),
        language="python",
    ),
    ExportFormat(
        "numcont",
        "AUTO-07p Python",
        ".py",
        "text/x-python",
        _through("auto7p.adapter:NumContAdapter"),
        aliases=("auto", "auto-07p", "auto07p", "bifurcation-auto7p", "bifurcation-numcont"),
        language="python",
    ),
    # code: rateml
    ExportFormat(
        "rateml",
        "RateML Python (Numba gufunc)",
        ".py",
        "text/x-python",
        _through("rateml.adapter:RateMLAdapter"),
        aliases=("rateml-python",),
        language="python",
    ),
    ExportFormat(
        "rateml-cuda",
        "RateML CUDA kernel",
        ".c",
        "text/x-c",
        _through("rateml.adapter:RateMLCudaAdapter"),
        aliases=("cuda",),
        language="c",
    ),
    ExportFormat(
        "rateml-driver",
        "RateML PyCUDA driver",
        ".py",
        "text/x-python",
        _through("rateml.adapter:RateMLDriverAdapter"),
        language="python",
    ),
]


def _import_tvb_zip(path):
    from tvbo.generate.backends.tvb.connectivity import from_tvb_zip

    return from_tvb_zip(path)


def _import_tvb_h5(path):
    from tvbo.generate.backends.tvb.connectivity import from_tvb_h5

    return from_tvb_h5(path)


def _import_bids(path, **kwargs):
    from tvbo.specify.datamodel import Network

    return Network.from_bids(path, **kwargs)


def _import_table(path, variables=None):
    from tvbo.specify.sources.table_files import import_table

    return import_table(path, variables)


_IMPORTERS: list[ExportFormat] = [
    ExportFormat(
        "tvb-zip",
        "TVB connectivity archive",
        ".zip",
        "application/zip",
        importer=_import_tvb_zip,
        description="TVB's connectivity zip: weights.txt, tract_lengths.txt and centres.txt, read into a Network.",
    ),
    ExportFormat(
        "tvb-h5",
        "TVB connectivity HDF5",
        ".h5",
        "application/x-hdf5",
        importer=_import_tvb_h5,
        description="TVB's connectivity HDF5 file (weights, tract_lengths, centres, region_labels), read into a Network.",
    ),
    ExportFormat(
        "bids-bep017",
        "BIDS BEP017 connectivity directory",
        "",
        "inode/directory",
        importer=_import_bids,
        aliases=("bep017",),
        description="A BIDS derivatives directory of BEP017 relationship matrices, read into a Network.",
    ),
    ExportFormat(
        "table",
        "Table with a header row",
        ".xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        importer=_import_table,
        extensions=(".csv", ".tsv", ".npz"),
        description="An Excel workbook, a delimited text file or a NumPy archive, read into named arrays by a declared mapping of its sheets and columns (`TableVariable`), the conversion an analysis's `table` runs.",
    ),
]


def _register_builtins() -> None:
    for fmt in (*_BUILTINS, *_IMPORTERS):
        register(fmt, overwrite=True)


_register_builtins()
