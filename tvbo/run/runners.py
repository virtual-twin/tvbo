"""The run of an experiment on each backend that has one, keyed by the backend's key.

`SimulationExperiment.run` checks what a run needs and dispatches through `RUNNERS`. Every runner takes the experiment, the initial conditions, the results root and a pre-rendered script, whether or not it reads them, so the dispatch is the backend key alone; a backend with no entry renders code and has no run path.
"""

from __future__ import annotations

import copy
import inspect

import jax
import jax.numpy as jnp
import numpy as np

from tvbo.run.graph import GraphRunner
from tvbo.run.results.types import (
    ExperimentResult,
    ExplorationResult,
    SimulationResult,
    TimeSeries,
    trajectory,
    tvb_monitor_results,
    tvb_observation_name,
)
from tvbo.specify.elaboration.connections import network_couplings
from tvbo.specify.pytree import Bunch
from tvbo.specify.records import as_list, keyed_items


def _of_its_sources(recorded: SimulationResult, observation) -> SimulationResult:
    """What a TVB monitor *recorded*, reduced to the variables *observation* names as its ``source``: a monitor records every variable the model offers."""
    sources = [str(getattr(source, "name", source)) for source in as_list(getattr(observation, "source", None))]
    window = recorded.full
    if not sources or not set(sources) <= set(window.coords["variable"].values.tolist()):
        return recorded
    return SimulationResult(data=window.sel(variable=sources), n_transient=window.sizes["time"] - recorded.data.sizes["time"])


def run_tvb(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment* on TVB: the simulator `execute` builds, integrated over the declared window, once or timed, its monitors' recordings and the host observations as the result."""
    declared = [str(name) for name, _ in keyed_items(experiment.explorations, "explorations")]
    if declared:
        raise ValueError(
            f"Backend 'tvb' runs no exploration in-process, and {experiment.label!r} declares {', '.join(declared)}. Emit a workflow kit (`tvbo workflow snakemake|nextflow|slurm --backend tvb`), whose tasks run each cell as a TVB run of its own, or run the sweep on a backend that runs explorations (tvboptim)."
        )
    from tvbo.generate.backends.base import BaseAdapter
    from tvbo.run.timing import RunTiming

    host = experiment._host_observations()  # read before the run, so a missing subject is refused before it
    timing = RunTiming.declared(experiment)

    def build():
        return experiment.execute(rendered_code=rendered_code)

    def integrate(simulator):
        """Run *simulator* over the declared window: the simulator, the step it opened at, and what its monitors recorded. TVB stamps step k at k * dt, and `execute`'s one configure on a history of H rows counted H - 1 steps before the first."""
        return simulator, simulator.current_step, simulator.run(**kwargs)

    # A timed evaluation integrates a simulator built anew from the same script, off the clock, so every evaluation covers the declared window from the declared opening.
    simulator_, start_step, simres = (
        integrate(build()) if timing is None else timing.run("integration", integrate, setup=build, read=lambda run: run[2])
    )
    settle = BaseAdapter(experiment).get_integration_info()["transient_time"]
    monitors = tvb_monitor_results(simulator_, simres, settle, start_step)

    observations = {}
    sim_result = None
    declared = dict(keyed_items(experiment.observations, "observations"))
    for m, recorded in monitors:
        name = tvb_observation_name(m)
        if type(m).__name__ == "Raw":
            sim_result = recorded
            # The raw trajectory is the integration series, and it is also an observation whenever the experiment asked for one. Recorded only under `.data`, a declared raw observation is missing from `observations` entirely, so a caller asking each backend by name whether it emitted what was declared is told this one did not — while the template's own default `Raw()`, which no experiment asked for, stays out of `observations`.
            if name not in declared:
                continue
        observations[name] = _of_its_sources(recorded, declared.get(name))
    observations.update(host)

    if sim_result is None:
        # No Raw monitor: a copy of the first one recorded stands as the integration series.
        sim_result = copy.copy(monitors[0][1])

    # A Bunch so tvb results carry dot-access (result.observations.BOLD_TVB) like the jax/tvboptim backends; assigned after construction, which bypasses SimulationResult's own normalization.
    sim_result.observations = Bunch(observations)
    return ExperimentResult(
        integration=sim_result,
        source=experiment,
        name=experiment.label,
        **({} if timing is None else {"timing": timing.record()}),
    )


def run_tvboptim(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment* on tvboptim: a network of different dynamics per node through the HeterogeneousNetwork engine, any other through the generated `run_experiment`, handed what the spec resolves outside its own text."""
    # Heterogeneous networks (different dynamics per node) run in process through the tvboptim HeterogeneousNetwork engine rather than the homogeneous codegen path below.
    from tvbo.generate.backends.tvboptim.adapter import (
        handed_network,
        is_heterogeneous,
        run_heterogeneous_tvboptim,
        solver_weights,
    )

    if is_heterogeneous(experiment):
        # The in-process HeterogeneousNetwork engine integrates from the network's own defaults and does not yet apply the cross-experiment seeds resolved from ``results_root``, so a declared seed refuses loudly rather than returning a default-seeded (wrong) result.
        _declared = [
            label
            for label, seed in (
                ("initial_state.from_experiment", experiment._resolve_from_experiment_seed(results_root)),
                ("sourced Parameter (used:/measure:)", experiment._resolve_from_experiment_params(results_root)),
                ("initial_state.source_point='branch'", experiment._resolve_from_experiment_branch(results_root)),
                ("ExplorationAxis values or builder used:", experiment._resolve_builder_datarefs(results_root)),
                ("stimulus data used:", experiment._resolve_stimulus_datarefs(results_root)),
                ("optimization loss used:", experiment._loss_references() or None),
            )
            if seed is not None
        ]
        if _declared:
            raise NotImplementedError(
                "Heterogeneous tvboptim runs do not yet apply cross-experiment "
                "seeds, but this experiment declares: "
                + ", ".join(_declared)
                + ". Run the homogeneous tvboptim path, or remove the seed until "
                "the HeterogeneousNetwork engine supports it."
            )
        if getattr(experiment.execution, "timing", None) is not None:
            raise NotImplementedError(
                "`execution.timing` is declared on a network of different dynamics per node, which tvboptim integrates in process through its HeterogeneousNetwork engine, and that path times nothing. Time a network of one dynamics, or remove `execution.timing`."
            )
        return run_heterogeneous_tvboptim(experiment, **kwargs)

    import time

    benchmark = kwargs.pop("benchmark", False)
    timings = Bunch() if benchmark else None

    # Get the namespace (reuse execute to avoid code duplication)
    if benchmark:
        t0 = time.perf_counter()
    ns = experiment.execute("tvboptim", rendered_code=rendered_code)
    if benchmark:
        timings.code_generation = time.perf_counter() - t0

    # Mode defaults to 'all' - run complete workflow
    mode = kwargs.pop("mode", "all")

    node_labels = experiment.network.node_labels or None  # the xarray 'node' coord

    # One delayed coupling is enough to need the matrix, however many there are.
    any_delayed = any(getattr(coup, "delayed", False) for coup in network_couplings(experiment.network).values())
    delay_matrix = experiment.network_delays() if any_delayed else None

    net_obs = experiment.bound_observations()
    if not getattr(experiment, "_active_subject", None) and experiment.dataset_on_device():
        # On-device cohort: stack the whole cohort into a leading subject axis (B, ...) so the generated vmap driver maps one lane per subject, instead of one workflow job per subject.
        _batched, _subj_ids = experiment.resolve_dataset_observations_batched()
        net_obs.update(_batched)
        experiment._cohort_subject_ids = _subj_ids
    if net_obs:
        kwargs.setdefault("network_observations", net_obs)

    # Resolve InitialState.from_experiment -> the operating point another experiment already reached, loaded from its saved run and handed to the generated code as seed_dynamics. No-op unless method == from_experiment.
    _seed = experiment._resolve_from_experiment_seed(results_root)
    if _seed is not None:
        kwargs.setdefault("seed_dynamics", _seed)

    _pseed = experiment._resolve_from_experiment_params(results_root)
    if _pseed is not None:
        kwargs.setdefault("seed_params", _pseed)

    # source_point='branch': the source run's WHOLE branch is a per-cell seed (axis values + settled state per point), handed over as branch_seed so an independent exploration can restart an analysis at every branch point.
    _branch = experiment._resolve_from_experiment_branch(results_root)
    if _branch is not None:
        kwargs.setdefault("branch_seed", _branch)

    _bdata = experiment._resolve_builder_datarefs(results_root)
    if _bdata is not None:
        kwargs.setdefault("builder_data", _bdata)

    _sdata = experiment._resolve_stimulus_datarefs(results_root)
    if _sdata is not None:
        kwargs.setdefault("stimulus_data", _sdata)

    _ndata = experiment.network.sourced_transform_data("weight")
    if _ndata:
        kwargs.setdefault("network_data", _ndata)

    _lanes = experiment.network_realisations()
    if _lanes is not None:
        kwargs.setdefault("network_realisations", _lanes)

    kwargs = {**handed_network(ns, experiment.network), **kwargs}
    if mode in ("optimization", "all"):
        _named = (p.name for p in inspect.signature(ns.run_experiment).parameters.values() if p.kind is not p.VAR_KEYWORD)
        kwargs.update(experiment._resolve_loss_datarefs(results_root, taken={*_named, *kwargs}) or {})

    # Run the experiment with optional per-step timing
    if benchmark:
        # Run with detailed timing
        t0 = time.perf_counter()
        results = ns.run_experiment(
            weights=solver_weights(experiment.network),
            distances=experiment.network.distances,
            delays=delay_matrix,
            region_labels=node_labels,
            mode=mode,
            **kwargs,
        )
        # Wait for JAX async dispatch to complete
        jax.block_until_ready(results.result.data if hasattr(results, "result") else results)
        timings.total = time.perf_counter() - t0

        # Add timings to results and wrap in ExperimentResult
        results.timings = timings
        return ExperimentResult(results, experiment_name=experiment.label, source=experiment)
    else:
        raw_results = ns.run_experiment(
            weights=solver_weights(experiment.network),
            distances=experiment.network.distances,
            delays=delay_matrix,
            region_labels=node_labels,
            mode=mode,
            **kwargs,
        )
        return ExperimentResult(raw_results, experiment_name=experiment.label, source=experiment)


def run_jax(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment* on the generated JAX module, from its collected opening state, at the 64-bit setting in force."""
    state = experiment.collect_state(initial_conditions=initial_conditions)
    state = state.convert_dtype(target_dtype=jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32)

    jax_model, _jax_ns = experiment.execute(format="jax", _return_namespace=True, rendered_code=rendered_code, **kwargs)
    _run_fn = _jax_ns.get("run_experiment")
    if _run_fn is not None:
        # Template builds ExperimentResult directly (mirrors tvboptim backend).
        result = _run_fn(state)
        result.source = experiment
        result.name = result.name or experiment.label
        return result
    # Fallback: IC-finding kernel returns a tuple, not an ExperimentResult.
    ts = jax_model(state)
    return ExperimentResult.from_timeseries(ts, source=experiment, name=experiment.label)


def run_rateml_cuda(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment* through the generated RateML CUDA kernel."""
    from tvbo.generate.backends.rateml.cuda import run_cuda

    cuda_result = run_cuda(experiment, **kwargs)
    if isinstance(cuda_result, TimeSeries):
        return ExperimentResult.from_timeseries(cuda_result, source=experiment, name=experiment.label)
    return ExperimentResult(integration=cuda_result, source=experiment, name=experiment.label)


def run_python(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment* on the in-process Python integrator: the dynamics alone for one node, the graph runner for a network, cut to the measured window."""
    from tvbo.generate.backends.base import BaseAdapter
    from tvbo.specify.elaboration.nodes import declared_node_count
    from tvbo.specify.elaboration.observation_sampling import on_the_measurement_clock
    from tvbo.specify.elaboration.values import run_seed

    dt = experiment.integration.step_size
    settle = BaseAdapter(experiment).get_integration_info()["transient_time"]
    duration = kwargs.get("duration", experiment.integration.duration)
    net = experiment.network
    # A single explicit node still declares a network, so the graph runner takes it; the count alone decides for every other form.
    declared = net is not None and (declared_node_count(net) > 1 or bool(getattr(net, "nodes", None)))
    if not declared:
        opening = experiment.dynamics.get_initial_values(seed=run_seed(experiment))
        ts = experiment.dynamics.run(
            format="python", t=_step_grid(settle, duration, dt), integration=experiment.integration, u_0=opening
        )
    else:
        # normalize_weights=False: weight transforms are declared in the spec; the runner must not mutate the experiment's network in place.
        bnm = GraphRunner(net, normalize_weights=False, dt=dt, time_unit=experiment._clock())
        bnm.add_local_model(experiment.dynamics)
        bnm.add_couplings(BaseAdapter(experiment).resolve_couplings())
        ts = bnm.run(
            duration=settle + duration, dt=dt, integration=experiment.integration, seed=run_seed(experiment), start=-settle
        )
    recorded = ExperimentResult.from_timeseries(ts, source=experiment, name=experiment.label).integration
    data, n_settle = on_the_measurement_clock(recorded.data, 0.0, dt)
    measured = SimulationResult(data=data, n_transient=n_settle, observations=dict(recorded.observations or {}))
    return ExperimentResult(integration=measured, source=experiment, name=experiment.label)


def run_pde(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment* through the generated PDE solver, from an opening field given as `u0`/`u0_override` or *initial_conditions*, and return every recorded step."""
    ns = experiment.execute(format="pde", rendered_code=rendered_code)
    solve = ns.get("solve_pde")
    viz = ns.get("visualize")
    meta = ns.get("meta")

    if solve is None:
        raise RuntimeError("PDE backend did not expose solve_pde.")

    steps = kwargs.get("steps", None)
    out = kwargs.get("out", None)

    # Optional node-based initial condition and source
    u0_override = None
    src = kwargs.get("source", None)

    # Accept explicit u0 or u0_override kwarg
    u0_kw = kwargs.get("u0", None)
    if u0_kw is None:
        u0_kw = kwargs.get("u0_override", None)

    if u0_kw is not None:
        arr = np.asarray(u0_kw, dtype=float).ravel()
        if meta and isinstance(meta, dict):
            ndofs = int(meta.get("ndofs", arr.size) or arr.size)
            n_vars = int(meta.get("n_vars", 1))
            # Either one variable's field, or the whole stacked state.
            if arr.size not in (ndofs, n_vars * ndofs):
                raise ValueError(f"u0 length {arr.size} != ndofs {ndofs} (or {n_vars * ndofs} for all {n_vars} variables)")
        u0_override = arr
    elif initial_conditions is not None:
        # A TimeSeries contributes its final sample across ALL variables (stacked variable-major, like u0).
        if isinstance(initial_conditions, TimeSeries):
            arr = np.asarray(
                initial_conditions.data.isel(time=-1).values,
                dtype=float,
            ).ravel()
        else:
            arr = np.asarray(initial_conditions, dtype=float).ravel()
        if meta and isinstance(meta, dict):
            ndofs = int(meta.get("ndofs", arr.size) or arr.size)
            n_vars = int(meta.get("n_vars", 1))
            if arr.size not in (ndofs, n_vars * ndofs):
                raise ValueError(
                    f"initial_conditions length {arr.size} != ndofs {ndofs} (or {n_vars * ndofs} for all {n_vars} variables)"
                )
        u0_override = arr

    # Always compute and return a full TimeSeries (save_timeseries=True)
    solve_kwargs = dict(save_timeseries=True, outpath=out)
    if u0_override is not None:
        solve_kwargs["u0_override"] = u0_override
    if src is not None:
        solve_kwargs["source"] = src

    if steps is not None:
        solve_kwargs["steps"] = int(steps)
    u, U = solve(**solve_kwargs)

    if kwargs.get("visualize", False) and viz is not None:
        try:
            viz(u)
        except Exception:
            pass

    T = U.shape[0] if U is not None else 1
    t = np.arange(T) * float(meta.get("dt", 1.0))
    n_vars = int(meta.get("n_vars", 1))
    names = list(meta.get("variables") or [str(meta.get("unknown", "u"))])
    data_raw = U if U is not None else np.asarray(u)[np.newaxis, ...]
    data_np = np.asarray(data_raw, dtype=float).reshape(T, n_vars, -1)
    sim = SimulationResult(data=trajectory(data_np, t, names[:n_vars], range(data_np.shape[-1])))
    return ExperimentResult(
        integration=sim,
        source=experiment,
        name=experiment.label,
    )


def run_pyrates(
    experiment,
    initial_conditions,
    results_root,
    rendered_code,
    solver: str | None = None,
    inputs: dict | None = None,
    outputs: list[str] | None = None,
    matrix_edge_threshold: int = 100,
    **kwargs,
) -> ExperimentResult:
    """Run simulation using PyRates backend.

    Parameters
    ----------
    solver : str, optional
        ODE solver: "euler", "heun", "scipy". Defaults to mapped integration.method.
    inputs : dict, optional
        External inputs as {node/op/var: array} or will be auto-generated. An array holds one row per integration step of the whole run, the settle first.
    outputs : list[str], optional
        Variables to monitor. If None, monitors all state variables.
    matrix_edge_threshold : int, optional
        For networks with N > threshold nodes, use add_edges_from_matrix instead of YAML edges for efficiency. Default is 100. **kwargs Additional kwargs passed to circuit.run().

    Returns:
    -------
    ExperimentResult
    """
    from tvbo.generate.backends.pyrates.adapter import PyRatesAdapter

    adapter = PyRatesAdapter(experiment)
    return adapter.run(
        solver=solver,
        inputs=inputs,
        outputs=outputs,
        matrix_edge_threshold=matrix_edge_threshold,
        **kwargs,
    )


def run_networkdynamics(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment* on NetworkDynamics.jl through juliacall."""
    from tvbo.generate.backends.networkdynamics.adapter import NetworkDynamicsAdapter

    return NetworkDynamicsAdapter(experiment).run(**kwargs)


def run_modelingtoolkit(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment* on ModelingToolkit.jl through juliacall."""
    from tvbo.generate.backends.modelingtoolkit.adapter import ModelingToolkitAdapter

    return ModelingToolkitAdapter(experiment).run(**kwargs)


def run_julia(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment* on DifferentialEquations.jl through juliacall."""
    from tvbo.generate.backends.julia.diffeq import DiffEqAdapter

    return DiffEqAdapter(experiment).run(**kwargs)


def run_neuroml(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment* through the NeuroML/LEMS adapter."""
    from tvbo.generate.backends.neuroml.adapter import NeuroMLAdapter

    return NeuroMLAdapter(experiment).run(**kwargs)


def run_brian2(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment* on Brian2."""
    from tvbo.generate.backends.brian2.adapter import Brian2Adapter

    return Brian2Adapter(experiment).run(**kwargs)


def run_gillespie(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment* through the Gillespie adapter."""
    from tvbo.generate.backends.gillespie.adapter import GillespieAdapter

    return GillespieAdapter(experiment).run(**kwargs)


def _continuation(adapter_class, experiment, kwargs):
    """The continuations *adapter_class* runs on *experiment*, under the names the experiment declares, beside the explorations the Python integrator runs from ``exploration_kwargs``."""
    exploration_kwargs = kwargs.pop("exploration_kwargs", {})
    bif_result = adapter_class(experiment).run(**kwargs)
    return ExperimentResult(
        continuations=_wrap_bifurcation_result(experiment, bif_result),
        explorations=python_explorations(experiment, **exploration_kwargs),
        source=experiment,
        name=experiment.label,
    )


def run_bifurcationkit(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment*'s continuations on BifurcationKit.jl."""
    from tvbo.generate.backends.bifurcationkit.adapter import BifurcationKitAdapter

    return _continuation(BifurcationKitAdapter, experiment, kwargs)


def run_pyrates_bifurcation(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment*'s continuations on PyRates/PyCoBi (AUTO-07p)."""
    from tvbo.generate.backends.pyrates.bifurcation import PyRatesBifurcationAdapter

    return _continuation(PyRatesBifurcationAdapter, experiment, kwargs)


def run_numcont(experiment, initial_conditions, results_root, rendered_code, **kwargs):
    """Run *experiment*'s continuations on the in-tree AUTO-07p adapter (numcont)."""
    from tvbo.generate.backends.auto7p.adapter import NumContAdapter

    return _continuation(NumContAdapter, experiment, kwargs)


def python_explorations(experiment, **kwargs):
    """The declared explorations of *experiment* on the Python integrator: each cell is :func:`run_python` at that cell's values, for *duration* in steps of *dt* where *kwargs* give them."""
    explorations = getattr(experiment, "explorations", None) or {}
    if not explorations:
        return {}

    from itertools import product

    results = {}
    dt = kwargs.get("dt", experiment.integration.step_size)

    for name, exploration in explorations.items():
        axes = as_list(getattr(exploration, "space", None))
        axis_values = []
        axis_info = []
        for axis in axes:
            parameter = str(axis.parameter)
            values = list(getattr(axis, "explored_values", None) or [])
            if not values:
                # Fall back to the axis domain (lo/hi + n or step) so a domain-based sweep works here too, not only explicit lists.
                dom = getattr(axis, "domain", None)
                lo = getattr(dom, "lo", None) if dom is not None else None
                hi = getattr(dom, "hi", None) if dom is not None else None
                if lo is not None and hi is not None:
                    lo, hi = float(lo), float(hi)
                    n = int(getattr(dom, "n", 0) or 0)
                    step = getattr(dom, "step", None)
                    if n >= 1:
                        # n==1 -> linspace(lo, hi, 1) == [lo] (a single-point axis), not the 11-point default below.
                        values = [float(v) for v in jnp.linspace(lo, hi, n)]
                    elif step:
                        values = [float(v) for v in jnp.arange(lo, hi + float(step) / 2, float(step))]
                    else:
                        values = [float(v) for v in jnp.linspace(lo, hi, 11)]
            if not values:
                raise ValueError(f"Exploration {name!r} axis {parameter!r} needs explored_values or a domain (lo/hi)")
            axis_values.append(values)
            # Harmonized axis shape shared by every backend: Bunch(name, explored_values, n) — the coordinate source for ExplorationResult.as_grid().
            axis_info.append(Bunch(name=parameter, explored_values=jnp.asarray(values), n=len(values)))

        obs = getattr(exploration, "observable", None)
        output_name = getattr(obs, "output", None) or getattr(obs, "function", None) or getattr(obs, "name", None)
        output_names = [str(output_name)] if output_name else [next(iter(experiment.dynamics.state_variables))]
        cell = experiment.copy()
        cell.integration.duration = kwargs.get("duration", cell.integration.duration)
        cell.integration.step_size = dt
        swept = [cell.dynamics.parameters[str(axis.parameter).split(".")[-1]] for axis in axes]
        courses = []
        for values in product(*axis_values):
            for parameter, value in zip(swept, values, strict=True):
                parameter.value = float(value)
            courses.append(run_python(cell, None, None, None).integration.data.sel(variable=output_names))

        results[str(name)] = ExplorationResult(
            name=str(name),
            axes=axis_info,
            results=np.stack(courses),
            observable=", ".join(output_names),
            dt=dt,
            output_names=output_names,
            dims=courses[0].dims,
            nodes=courses[0].indexes.get("node"),
        )

    return results


def _wrap_bifurcation_result(experiment, bif_result):
    """Map adapter return (single result or dict) to named continuations dict."""
    if isinstance(bif_result, dict):
        return bif_result
    conts = getattr(experiment, "continuations", None) or {}
    name = next(iter(conts.keys())) if conts else "default"
    return {name: bif_result}


def _step_grid(settle: float, duration: float, dt: float) -> np.ndarray:
    """The times a Python run records, *dt* apart from ``-settle`` to *duration*, both ends included, so the settle ends at 0 and the window after it holds the ``duration / dt`` samples every other backend records."""
    from tvbo.specify.elaboration.observation_sampling import tvb_iround

    return dt * np.arange(-tvb_iround(settle / dt), tvb_iround(duration / dt) + 1)


RUNNERS = {
    "tvb": run_tvb,
    "tvboptim": run_tvboptim,
    "jax": run_jax,
    "rateml-cuda": run_rateml_cuda,
    "python": run_python,
    "pde": run_pde,
    "pyrates": run_pyrates,
    "networkdynamics": run_networkdynamics,
    "modelingtoolkit": run_modelingtoolkit,
    "bifurcationkit": run_bifurcationkit,
    "pyrates-bifurcation": run_pyrates_bifurcation,
    "numcont": run_numcont,
    "julia": run_julia,
    "neuroml": run_neuroml,
    "lems": run_neuroml,
    "brian2": run_brian2,
    "gillespie": run_gillespie,
}
"""Backend key → its runner."""
