"""Built-in export-format registrations.

Importing this module populates :mod:`tvbo.export.registry` with every backend that ships with TVBO. Third-party packages can register their own formats the same way (preferably in their own module's import-time code).

Each renderer is a thin closure ``(experiment, **kwargs) -> str``. Heavy adapter imports happen *inside* the closure so that simply listing formats does not pull in optional dependencies (Mako templates, NeuroML, …).
"""

from __future__ import annotations

from .registry import ExportFormat, StartKind, register

# Serialisation (LinkML YAML / openMINDS JSON-LD of recorded runs)


def _render_yaml(exp, **kw) -> str:
    return exp.to_yaml(filepath=kw.get("filepath"))


def _render_pyrates_yaml(exp, **kw) -> str:
    return exp.to_yaml(filepath=kw.get("filepath"), format="pyrates")


def _render_openminds(exp, outputfile=None, results=None, subject_details=False, **kw) -> str:
    import json

    from tvbo.adapters.openminds import to_openminds

    return json.dumps(to_openminds(exp, outputfile, results, subject_details), indent=kw.get("indent", 2))


def _import_openminds(path):
    from tvbo.adapters.openminds import load_openminds

    return load_openminds(path)


# Reports (markdown / pdf)


def _render_markdown(exp, **kw) -> str:
    return exp.report(format="markdown", **kw)


def _render_pdf(exp, **kw) -> str:
    # report() writes the PDF to *outputfile*; return value is the path/empty
    return exp.report(format="pdf", **kw) or ""


# Code generation (delegates to existing render_code branches via templates)


def _codegen_context(exp, **kw) -> dict:
    """The model and coupling every code template renders, resolved once by the adapter.

    ``BaseAdapter`` reads ``network.coupling`` — where a coupling is declared — and names the default. A template deriving its own is a second answer to a question the adapter already answers, and the two drift.

    Both callers write the integrator's update step out symbolically, so the integration is checked here too: a method with no closed form reaches the template as an unset ``update_expression`` and fails there on ``'NoneType' object has no attribute 'equation'``, which names neither the method nor the reason.
    """
    from tvbo.adapters.base import BaseAdapter
    from tvbo.utils import integration_method

    integration = getattr(exp, "integration", None)
    if integration is not None:
        integration.enrich()
        if getattr(integration, "update_expression", None) is None:
            canonical = integration_method(integration.method, strict=False)
            raise ValueError(
                f"integration method {integration.method!r} ({canonical or 'a spelling tvbo does not know'}) has no "
                "symbolic update expression, and this backend renders the update step. Declare a fixed-step method, or "
                "run it on a backend that supplies its own solver."
            )

    adapter = BaseAdapter(exp)
    kw.setdefault("model", exp.dynamics)
    kw.setdefault("coupling", adapter.get_default_coupling())
    # The settle plan, resolved once: which window to integrate and which leading part of it is not measurement. A template computing `transient_time + duration` for itself is a second answer to a question the adapter already answers, and that is how TVB and tvboptim came to disagree about what `duration` means.
    kw.setdefault("settle", adapter.get_integration_info())
    return kw


def _coupling_evaluation(exp) -> str | None:
    """*exp*'s ``coupling_evaluation`` where it changes the system integrated (`coupling_evaluation_in_effect`), else ``None``."""
    from tvbo.adapters.base import coupling_evaluation_in_effect, declared_node_count

    return coupling_evaluation_in_effect(getattr(exp, "integration", None), declared_node_count(getattr(exp, "network", None)))


def _refuse_declared_delays(exp, backend: str) -> None:
    """Refuse a network that declares its delays on *backend*, whose renderer derives them itself (`tvbo.adapters.base.refuse_declared_delays`)."""
    from tvbo.adapters.base import refuse_declared_delays

    refuse_declared_delays(getattr(exp, "network", None), backend)


def _render_tvb(exp, **kw):
    """TVB's simulator computes the coupling once per step and hands it to every stage of its integrator's scheme, so a declared ``coupling_evaluation: per_stage`` is refused wherever it would integrate another system (`_coupling_evaluation`)."""
    from tvbo.classes.experiment import templates

    _refuse_declared_delays(exp, "tvb")
    if _coupling_evaluation(exp) == "per_stage":
        raise NotImplementedError(
            f"integration.coupling_evaluation: per_stage re-evaluates the coupling at every stage of {exp.integration.method}, and TVB's simulator "
            "computes it once per step and holds it across the stages. Run the network on tvboptim, jax or networkdynamics, which honour "
            "per_stage, or declare per_step."
        )
    template = templates.lookup.get_template("tvbo-tvb-SimulationExperiment.py.mako")
    return template.render(experiment=exp, **_codegen_context(exp, **kw))


def _render_jax(exp, **kw):
    """The jax template re-evaluates the coupling at each stage's state under ``coupling_evaluation: per_stage`` (``per_stage_coupling``) and holds the step's under ``per_step``. A delayed coupling reads its sources off the history buffer at the step's delay, which no stage time can shift, so ``per_stage`` over a delayed coupling is refused."""
    from tvbo.adapters.observation_sampling import resolve_observation_sampling
    from tvbo.classes.experiment import templates
    from tvbo.utils import keyed_items

    _refuse_declared_delays(exp, "jax")
    template = templates.lookup.get_template("autodiff/tvbo-jax-sim.py.mako")
    # The same shared resolver the tvboptim runtime uses, so every Python backend agrees.
    dt = exp.integration.step_size
    kw.setdefault(
        "obs_sampling",
        {
            name: resolve_observation_sampling(obs, dt)
            for name, obs in keyed_items(getattr(exp, "observations", None), "observations")
        },
    )
    context = _codegen_context(exp, **kw)
    per_stage = _coupling_evaluation(exp) == "per_stage"
    coupling = context["coupling"]
    if per_stage and coupling is not None and coupling.delayed and exp.horizon > 1:
        raise NotImplementedError(
            f"integration.coupling_evaluation: per_stage re-evaluates the coupling at every stage of {exp.integration.method}, and the jax "
            f"backend reads the delayed coupling {coupling.name} off its history buffer at the step's delays, which it cannot shift to a stage's time. "
            "Run the network on tvboptim, which honours per_stage over a delayed coupling, or declare per_step."
        )
    context.setdefault("per_stage_coupling", per_stage)
    context.setdefault("node_labels", [str(label) for label in exp.network.node_labels] if exp.network is not None else [])
    return template.render(experiment=exp, **context)


def _render_tvboptim(exp, **kw):
    from tvbo.adapters.tvboptim import TvboptimAdapter
    from tvbo.classes.experiment import templates
    from tvbo.templates.tvboptim.utils import refuse_misbound_arguments, refuse_unrenderable_declared_delays

    refuse_unrenderable_declared_delays(exp)
    refuse_misbound_arguments(exp)
    template = templates.lookup.get_template("tvboptim/tvbo-tvboptim-experiment.py.mako")
    adapter = TvboptimAdapter(exp)
    # Which couplings this experiment has is the adapter's answer, not the template's.
    kw.setdefault("all_couplings", adapter.resolve_couplings())
    # And so is the window it integrates: which part settles and which is measured, in time and in steps. See `_codegen_context`, which hands the same answer to the backends that share it.
    kw.setdefault("settle", adapter.get_integration_info())
    # And the seed the run draws from (`run_seed`), which the template reads and never resolves itself.
    kw.setdefault("random_seed", adapter.get_execution_info()["random_seed"])
    # And the observations a fit evaluates at each saved iterate, with the closure an iterate traces.
    kw["trajectory_observations"], kw["trajectory_closure"] = adapter.resolve_trajectory_observations()
    # Resolve network- and dataset-sourced observation pointers once, in Python, and hand the {obs_name: measure} mapping to the template (which only emits code). Both bind at run_experiment time via _bind_network_observations.
    measures = dict(exp.network_observation_measures)
    measures.update(exp.dataset_observation_targets)
    kw.setdefault("network_obs_measures", measures)
    # Model-side gather (keyed by label, never positional) that aligns a simulated observable to a by_label empirical target's shared nodes in the loss.
    kw.setdefault("dataset_reconcile_indices", exp.dataset_reconcile_indices())
    return template.render(experiment=exp, **kw)


def _render_pde(exp, **kw):
    from tvbo.classes.experiment import templates

    template = templates.lookup.get_template("tvbo-pde-fem.py.mako")
    return template.render(experiment=exp, **kw)


def _render_julia(exp, **kw):
    from tvbo.adapters.diffeq import DiffEqAdapter

    return DiffEqAdapter(exp).render_code(**kw)


def _render_networkdynamics(exp, **kw):
    from tvbo.adapters.networkdynamics import NetworkDynamicsAdapter

    return NetworkDynamicsAdapter(exp).render_code(**kw)


def _render_modelingtoolkit(exp, **kw):
    from tvbo.adapters.modelingtoolkit import ModelingToolkitAdapter

    return ModelingToolkitAdapter(exp).render_code(**kw)


def _render_bifurcationkit(exp, **kw):
    from tvbo.adapters.bifurcationkit import BifurcationKitAdapter

    return BifurcationKitAdapter(exp).render_code(**kw)


def _render_pyrates_bifurcation(exp, **kw):
    from tvbo.adapters.pyrates_bifurcation import PyRatesBifurcationAdapter

    return PyRatesBifurcationAdapter(exp).render_code(**kw)


def _render_numcont(exp, **kw):
    from tvbo.adapters.numcont import NumContAdapter

    return NumContAdapter(exp).render_code(**kw)


def _render_neuroml(exp, **kw):
    from tvbo.adapters.neuroml import NeuroMLAdapter

    kw.setdefault("use_standard_types", True)
    return NeuroMLAdapter(exp).render_code(**kw)


def _render_lems(exp, **kw):
    from tvbo.adapters.neuroml import NeuroMLAdapter

    kw.setdefault("use_standard_types", False)
    return NeuroMLAdapter(exp).render_code(**kw)


def _render_brian2(exp, **kw):
    from tvbo.adapters.brian2 import Brian2Adapter

    return Brian2Adapter(exp).render_code(**kw)


def _render_rateml_python(exp, **kw):
    from tvbo.classes.experiment import templates

    template = templates.lookup.get_template("rateml/tvbo-rateml-python.py.mako")
    return template.render(model=exp.dynamics, experiment=exp, **kw)


def _render_rateml_cuda(exp, **kw):
    from tvbo.adapters.base import dynamics_library
    from tvbo.classes.experiment import templates
    from tvbo.codegen.code import _CKeywordsMixin, refuse_declared_names
    from tvbo.export.registry import _VARIABLES
    from tvbo.templates.rateml.utils import KERNEL_NAMES

    _refuse_declared_delays(exp, "cuda")
    refuse_declared_names(dynamics_library(exp).values(), _CKeywordsMixin.reserved_words, "a reserved word of C", _VARIABLES)
    taken = KERNEL_NAMES | {f"d{state}" for state in exp.dynamics.state_variables}
    refuse_declared_names([exp.dynamics], taken, "a name the CUDA kernel defines itself", _VARIABLES)
    template = templates.lookup.get_template("rateml/tvbo-rateml-cuda.c.mako")
    return template.render(model=exp.dynamics, experiment=exp, **kw)


def _render_rateml_driver(exp, **kw):
    from tvbo.classes.experiment import templates

    _refuse_declared_delays(exp, "cuda")
    template = templates.lookup.get_template("rateml/tvbo-rateml-driver.py.mako")
    return template.render(model=exp.dynamics, experiment=exp, **kw)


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
        parameter_starts=None,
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
        parameter_starts=None,
    ),
    # reports
    ExportFormat(
        "markdown",
        "Markdown report",
        ".md",
        "text/markdown",
        _render_markdown,
        aliases=("md", "report"),
        parameter_starts=None,
    ),
    ExportFormat("pdf", "PDF report", ".pdf", "application/pdf", _render_pdf, writes_file=True, parameter_starts=None),
    # standards
    ExportFormat(
        "neuroml",
        "NeuroML (standard IRI components)",
        ".nml",
        "application/xml",
        _render_neuroml,
        aliases=("nml",),
        language="xml",
        events="integrated",
        model_events=True,
        noise="none",
        states_method=False,
    ),
    ExportFormat(
        "lems",
        "LEMS (custom components)",
        ".xml",
        "application/xml",
        _render_lems,
        language="xml",
        events="integrated",
        model_events=True,
        noise="none",
        states_method=False,
    ),
    # code: python
    ExportFormat(
        "tvb",
        "TVB Python",
        ".py",
        "text/x-python",
        _render_tvb,
        language="python",
        events="integrated",
        timing=True,
        noise="per_state",
    ),
    ExportFormat(
        "tvboptim",
        "tvboptim Python",
        ".py",
        "text/x-python",
        _render_tvboptim,
        aliases=("tvb-optim",),
        language="python",
        parameter_starts=tuple(k for k in StartKind if k not in (StartKind.COUPLING_TIME, StartKind.EVENT_TIME)),
        events="integrated",
        model_events=True,
        timing=True,
        noise="shared",
    ),
    ExportFormat(
        "jax",
        "JAX Python",
        ".py",
        "text/x-python",
        _render_jax,
        aliases=("autodiff",),
        language="python",
        events="integrated",
        model_events=True,
        noise="per_state",
    ),
    ExportFormat(
        "pde",
        "PDE-FEM Python",
        ".py",
        "text/x-python",
        _render_pde,
        aliases=("pde-fem", "pde-python"),
        language="python",
        events="integrated",
    ),
    ExportFormat(
        "brian2",
        "Brian2 Python (spiking)",
        ".py",
        "text/x-python",
        _render_brian2,
        aliases=("brian",),
        language="python",
        events="integrated",
        model_events=True,
        noise="own",
    ),
    # code: julia
    ExportFormat(
        "julia",
        "Julia (DifferentialEquations.jl)",
        ".jl",
        "text/plain",
        _render_julia,
        aliases=("diffeq", "differentialequations"),
        language="julia",
        noise="per_state",
    ),
    ExportFormat(
        "networkdynamics",
        "NetworkDynamics.jl",
        ".jl",
        "text/plain",
        _render_networkdynamics,
        aliases=("nd", "networkdynamics.jl"),
        language="julia",
        parameter_starts=(StartKind.NODE,),
        events="integrated",
        noise="per_state",
    ),
    ExportFormat(
        "modelingtoolkit",
        "ModelingToolkit.jl",
        ".jl",
        "text/plain",
        _render_modelingtoolkit,
        aliases=("mtk", "modelingtoolkit.jl"),
        language="julia",
        noise="none",
    ),
    ExportFormat(
        "bifurcationkit",
        "BifurcationKit.jl",
        ".jl",
        "text/plain",
        _render_bifurcationkit,
        aliases=("bifurcationkit.jl", "bifurcation", "bifurcation-julia"),
        language="julia",
        events="continuation",
    ),
    ExportFormat(
        "pyrates-bifurcation",
        "PyRates / AUTO-07p bifurcation",
        ".py",
        "text/x-python",
        _render_pyrates_bifurcation,
        aliases=("pyrates-bif", "pycobi", "bifurcation-pyrates"),
        language="python",
        events="continuation",
    ),
    ExportFormat(
        "numcont",
        "AUTO-07p model (Fortran)",
        ".f90",
        "text/x-fortran",
        _render_numcont,
        aliases=("auto", "auto-07p", "auto07p", "bifurcation-auto7p", "bifurcation-numcont"),
        events="continuation",
    ),
    # code: rateml
    ExportFormat(
        "rateml",
        "RateML Python (Numba gufunc)",
        ".py",
        "text/x-python",
        _render_rateml_python,
        aliases=("rateml-python",),
        language="python",
    ),
    ExportFormat(
        "rateml-cuda",
        "RateML CUDA kernel",
        ".c",
        "text/x-c",
        _render_rateml_cuda,
        aliases=("cuda",),
        language="c",
        noise="per_state",
    ),
    ExportFormat("rateml-driver", "RateML PyCUDA driver", ".py", "text/x-python", _render_rateml_driver, language="python"),
]


def _import_tvb_zip(path):
    from tvbo.adapters.tvb import from_tvb_zip

    return from_tvb_zip(path)


def _import_tvb_h5(path):
    from tvbo.adapters.tvb import from_tvb_h5

    return from_tvb_h5(path)


def _import_bids(path, **kwargs):
    from tvbo.classes.network import Network

    return Network.from_bids(path, **kwargs)


def _import_table(path, variables=None):
    from tvbo.data.array_formats import import_table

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
        extensions=(".csv", ".tsv"),
        description="An Excel workbook, or a delimited text file, read into named arrays by a declared mapping of its sheets and columns (`TableVariable`), the conversion an analysis's `table` runs.",
    ),
]


def _register_builtins() -> None:
    for fmt in (*_BUILTINS, *_IMPORTERS):
        register(fmt, overwrite=True)


_register_builtins()
