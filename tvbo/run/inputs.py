"""What a run hands a generated program that its text does not hold: the connectome, the observations bound from data, and every array another run or an analysis computed.

A program takes them as parameters of its `run_experiment`, and `handed` resolves the ones it names from the experiment, so a program states what it needs by its own signature and a frozen one is handed the same as a fresh one.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import xarray as xr

from tvbo.specify.elaboration.connections import network_couplings
from tvbo.specify.elaboration.exploration import axis_points, axis_references
from tvbo.specify.elaboration.nodes import node_parameter_arrays
from tvbo.specify.records import as_list, keyed_items


def handed(program, experiment, results_root=None, initial_conditions=None, **given) -> dict[str, Any]:
    """The arguments the function *program* names and *given* does not, each resolved from *experiment* (`INPUTS`), and those its losses read under names of their own; one that resolves to nothing is left to the program's default."""
    parameters = inspect.signature(program).parameters
    arguments = {}
    for name, resolve in INPUTS.items():
        if name in parameters and name not in given:
            value = resolve(experiment, results_root, initial_conditions)
            if value is not None:
                arguments[name] = value
    fits = given.get("mode", "all") in ("optimization", "all")
    if fits and any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters.values()):
        arguments |= sourced_loss_arguments(experiment, results_root, taken={*parameters, *given}) or {}
    return arguments


def _weights(experiment, *_):
    """The weights as the network stores them, since the program applies the declared transforms itself."""
    from tvbo.generate.backends.tvboptim.adapter import solver_weights

    return solver_weights(experiment.network)


def _delays(experiment, *_):
    """The delay of each connection, where one coupling is delayed."""
    delayed = any(getattr(coupling, "delayed", False) for coupling in network_couplings(experiment.network).values())
    return experiment.network_delays() if delayed else None


def _network_observations(experiment, *_):
    """The observations bound from data: the network's measures and the dataset's targets, of the running subject or, on a device that runs the whole cohort at once, of every subject along a leading axis."""
    bound = experiment.bound_observations()
    if not getattr(experiment, "_active_subject", None) and experiment.dataset_on_device():
        batched, experiment._cohort_subject_ids = experiment.resolve_dataset_observations_batched()
        bound.update(batched)
    return bound or None


def _simulation_state(experiment, _, initial_conditions):
    """The state the generated kernel opens on, at the 64-bit setting in force."""
    import jax

    double = jax.config.read("jax_enable_x64")
    return experiment.collect_state(initial_conditions).convert_dtype(target_dtype=jnp.float64 if double else jnp.float32)


def _opening_field(experiment, _, initial_conditions):
    """The state a field system opens on: *initial_conditions*, or the last sample of the course given."""
    from tvbo.run.results.timeseries import TimeSeries

    course = isinstance(initial_conditions, TimeSeries)
    return np.asarray(initial_conditions.data)[-1].ravel() if course else initial_conditions


def bound_observations(experiment) -> dict[str, Any]:
    """The observations of *experiment* a tool does not compute, since they are read from data or from the connectome, by name.

    Raises:
        ValueError: An observation reads one subject's data and no subject is active.
    """
    bound = {**experiment.bound_observations(), **experiment.connectome_observations()}
    unbound = sorted(set(experiment.dataset_observation_targets) - set(bound))
    if unbound:
        raise ValueError(
            f"{', '.join(repr(name) for name in unbound)} is read from one subject's data (`dataset.subject.*`), and no subject is active. "
            "Run the experiment with `active_subject`, as the per-subject workflow fan-out does."
        )
    return bound


def _connection_delays(experiment, *_):
    """The delays a circuit is joined with."""
    from tvbo.generate.backends.pyrates.adapter import connection_delays

    return connection_delays(experiment)


INPUTS = {
    "weights": _weights,
    "distances": lambda experiment, *_: experiment.network.distances,
    "delays": _delays,
    "connection_weights": lambda experiment, *_: np.asarray(experiment.network.matrix("weight", format="dense"), dtype=float),
    "connection_delays": _connection_delays,
    "region_labels": lambda experiment, *_: experiment.network.node_labels or None,
    "transform_network": lambda experiment, *_: experiment.network,
    "connectivity": lambda experiment, *_: experiment.network.execute("tvb", time_unit=experiment.clock()),
    "opening_state": lambda experiment, *_: experiment.opening_state(),
    "node_parameters": lambda experiment, *_: node_parameter_arrays(experiment.network, experiment.dynamics),
    "simulation_state": _simulation_state,
    "u0": _opening_field,
    "network_observations": _network_observations,
    "network_data": lambda experiment, *_: experiment.network.sourced_transform_data("weight") or None,
    "network_realisations": lambda experiment, *_: experiment.network_realisations(),
    "seed_dynamics": lambda experiment, results_root, _: source_endpoint(experiment, results_root),
    "seed_params": lambda experiment, results_root, _: sourced_parameters(experiment, results_root),
    "branch_seed": lambda experiment, results_root, _: source_branch(experiment, results_root),
    "builder_data": lambda experiment, results_root, _: sourced_axes(experiment, results_root),
    "stimulus_data": lambda experiment, results_root, _: sourced_stimuli(experiment, results_root),
}
"""Parameter of a program's `run_experiment`, or of the factory of its simulator, → how a run resolves it from the experiment, its results root and the initial conditions it was given."""


SOURCED = ("seed_dynamics", "seed_params", "branch_seed", "builder_data", "stimulus_data")
"""The inputs read from the result of another run."""


def _source_result(experiment, results_root, source_id):
    """Path to the ``from_experiment`` source run's saved result HDF5.

    Delegates to the shared cross-experiment container locator (:func:`tvbo.specify.sources.containers.locate_exp_container`) — globs ``results_root``, else the results directory of the study the experiment was loaded from (:func:`tvbo.specify.sources.references.reference_results_root`), by the ``exp-<id>_`` stem, or ``sim-<id>_`` in a BEP034 dataset, skipping the network sidecar, and raises if the source hasn't been run yet. A per-subject source is read at this run's own active subject and session, so a per-subject experiment warm-starts from the same subject's shard. Shared by the seed / branch / parameter resolvers and by every ``DataRef`` consumer, so all locate one code path.
    """
    from tvbo.specify.sources.containers import locate_exp_container
    from tvbo.specify.sources.references import reference_results_root

    source_file = getattr(experiment, "_source_file", None)
    return locate_exp_container(
        reference_results_root(results_root, Path(source_file).parent if source_file else None),
        source_id,
        subject=getattr(experiment, "_active_subject", None),
        session=getattr(experiment, "_active_session", None),
    )


def source_endpoint(experiment, results_root=None):
    """Load the operating point for ``initial_state.method == from_experiment``.

    The source experiment exposes its settled per-node state as observations named ``<state_variable>_final`` (e.g. ``theta_final``). This locates that experiment's saved result in ``results_root`` (:func:`_source_result`) and reads one ``<sv>_final`` per state variable of *this* experiment. Everything is keyed by name/dim, never positional, the source's nodes laid out on this network's by name (:func:`tvbo.specify.sources.node_order.on_node_order`): the result is a ``{state_variable_name: (n_nodes,)}`` dict that the generated code places into its own canonical rows. For a swept source (an adiabatic ramp) the operating point is the last recorded point (``source_point``; default ``'endpoint'``).

    Returns the name-keyed IC dict, or ``None`` when this experiment does not use ``from_experiment``. For ``source_point == 'branch'`` this returns ``None`` — the whole recorded branch is a per-cell seed, resolved by :func:`source_branch`.
    """
    return _source_state(experiment, results_root, branch=False)


def source_branch(experiment, results_root=None):
    """Load the WHOLE recorded branch for ``source_point == 'branch'``.

    Where :func:`source_endpoint` picks one settled point, this keeps the source run's swept dimension, so every ``<sv>_final`` observation loads as ``(n_cells, n_nodes)`` and the swept-axis coordinate supplies the per-cell parameter values ``(n_cells,)``. An independent exploration can then restart an analysis (Lyapunov exponents, Jacobian/Floquet spectra, basin sampling, perturbation kicks, first-passage, …) at every branch point in parallel — the per-cell, cross-experiment counterpart of the single operating point above. Returns ``{axis_name, axis_values, seeds, n_cells}`` (``seeds`` a name-keyed ``{sv: (n_cells, n_nodes)}`` dict), or ``None`` when this experiment does not use ``from_experiment`` with ``source_point='branch'``.
    """
    return _source_state(experiment, results_root, branch=True)


def _source_state(experiment, results_root=None, *, branch: bool):
    """Shared loader behind the two ``from_experiment`` resolvers.

    Locates the source run and reads the ``<sv>_final`` settled-state observations, keyed by state-variable name (never positional). With ``branch=False`` it selects a single point (``source_point``; default ``endpoint``) → ``{sv: (n_nodes,)}``; with ``branch=True`` it keeps the swept dimension → the branch dict described in :func:`source_branch`. Returns ``None`` when the experiment's ``source_point`` mode does not match ``branch``.
    """
    ini = getattr(experiment, "initial_state", None)
    if ini is None or str(getattr(ini, "method", "") or "") != "from_experiment":
        return None
    point = str(getattr(ini, "source_point", "") or "endpoint")
    # Each resolver owns exactly one mode, so the run() call site can invoke both.
    if branch != (point == "branch"):
        return None
    src = getattr(ini, "source_experiment", None)
    if src is None:
        raise ValueError("initial_state.method=from_experiment requires source_experiment")
    source_id = int(getattr(src, "id", src))

    # State variables of THIS experiment → which <sv>_final observations to load. Keyed by name; the generated code places each into its own row.
    declared = keyed_items(experiment.dynamics.state_variables, "state_variables")
    sv_names = [getattr(sv, "name", None) or key for key, sv in declared]

    src_h5 = _source_result(experiment, results_root, source_id)
    n_nodes = len(experiment.network.nodes) if experiment.network.nodes else None

    def _node_dim(da):
        if n_nodes is not None:
            for d in da.dims:
                if da.sizes[d] == n_nodes:
                    return d
        for d in da.dims:
            if "node" in str(d).lower():
                return d
        return da.dims[-1]

    # Last-declared first: that is the algorithm whose endpoint the run actually finished at, and guessing would warm-start from an untuned state that looks tuned. A consumer that runs no algorithm of its own reads the order the source declared.
    alg_names = [key for key, _ in keyed_items(getattr(experiment, "algorithms", None), "algorithms")]
    seed_producers = [str(a) for a in reversed(alg_names) if a]
    from tvbo.specify.sources.node_order import on_node_order
    from tvbo.specify.sources.references import refuse_whole_run_source
    from tvbo.specify.sources.result_records import match_output, source_producers

    if not seed_producers:
        seed_producers = source_producers(src_h5)

    def _final_key(ds, sv):
        try:
            return match_output(ds.data_vars, f"{sv}_final", prefer=seed_producers)
        except KeyError as exc:
            if "is recorded by" in str(exc):
                raise  # an ambiguity, not an absence — its own message names the candidates
            raise KeyError(
                f"initial_state.from_experiment: source experiment {source_id} does not "
                f"record '{sv}_final'. The source must expose its settled state as an "
                f"observation named '{sv}_final' for each state variable."
            ) from None

    def _final(ds, sv):
        what = f"initial_state.from_experiment: '{sv}_final' of source experiment {source_id}"
        return on_node_order(ds[_final_key(ds, sv)], None, experiment.node_order, what)

    ds = xr.open_dataset(src_h5, engine="h5netcdf")
    try:
        refuse_whole_run_source(ds, source_id)
        if not branch:
            seed = {}
            sel = -1 if (point in ("", "endpoint")) else int(point)
            for sv in sv_names:
                da = _final(ds, sv)
                for d in [d for d in da.dims if d != _node_dim(da)]:
                    da = da.isel({d: sel})
                seed[sv] = jnp.asarray(da.values).ravel()
            return seed

        seeds, axis_values, axis_name, n_cells = {}, None, None, None
        for sv in sv_names:
            da = _final(ds, sv)
            nd = _node_dim(da)
            sweep = [d for d in da.dims if d != nd]
            if len(sweep) != 1:
                raise ValueError(
                    "initial_state.from_experiment source_point='branch' expects the source "
                    f"'{sv}_final' to have exactly one swept dimension besides nodes; got "
                    f"dims {tuple(da.dims)}. Only a single-axis branch can be restarted per cell."
                )
            sd = sweep[0]
            da = da.transpose(sd, nd)  # (n_cells, n_nodes), by name
            seeds[sv] = jnp.asarray(da.values)
            if axis_values is None:
                axis_name = str(sd)
                if sd not in da.coords:
                    raise ValueError(
                        "initial_state.from_experiment source_point='branch': the source's "
                        f"'{sv}_final' has no coordinate on its swept dim '{sd}', so the per-cell "
                        "parameter values are unavailable — the restart would run at wrong values. "
                        "The source experiment must record its swept axis (a warm-start scan does)."
                    )
                axis_values = np.asarray(da.coords[sd].values)
                n_cells = int(da.sizes[sd])
            elif int(da.sizes[sd]) != n_cells:
                raise ValueError(
                    "initial_state.from_experiment source_point='branch': state variables "
                    "disagree on the number of recorded branch points."
                )
    finally:
        ds.close()
    return {
        "axis_name": axis_name,
        "axis_values": jnp.asarray(axis_values, dtype=float),
        "seeds": seeds,
        "n_cells": n_cells,
    }


def sourced_parameters(experiment, results_root=None):
    """Load model PARAMETERS sourced from another experiment.

    A parameter (dynamics **or** coupling) obtains its value from a sibling run in one of two spellings, both resolved through the one shared ``DataRef`` path (:mod:`tvbo.specify.sources.dataref`):

    * ``used: {experiment, output, sel, reconcile}`` — the explicit cross-container reference: any experiment's recorded observation, a tuned free parameter it persisted as ``estimate__<name>`` (warm-start / prior location, e.g. ``wLRE``), optionally one swept point (``sel``) and label ``reconcile``. Self-contained, so it resolves with or without ``initial_state.from_experiment``.
    * ``measure: <name>`` in a ``method=from_experiment`` experiment — the no-``sel`` shorthand whose WHERE is the enclosing ``source_experiment`` and whose value is the settled operating point (``source_point``).

    Per-node **vectors and per-edge matrices** are both handled; a source array with node-label coordinates is reconciled to THIS experiment's network **by label** (alias-aware, on every node axis), unless its ``used:`` declares ``reconcile: none``. An unlabelled source array is taken in model order. Returns ``{param_name: ndarray}``, or ``None`` when nothing sources a value.

    A *local* ``used:`` — one carrying neither ``experiment`` nor ``iri`` — names one of this experiment's own outputs and is resolved by the in-run machinery instead, so it is skipped here rather than reaching ``locate_container``, which raises on a reference with no WHERE.
    """
    from tvbo.specify.elaboration.shapes import dynamics_sizes, resolve_shape, shape_terms
    from tvbo.specify.sources import dataref as _dref
    from tvbo.specify.sources.node_order import reconcile_by_label
    from tvbo.specify.sources.references import is_local_ref, refuse_whole_run_source, source_id_int
    from tvbo.specify.sources.result_records import match_output

    ini = getattr(experiment, "initial_state", None)
    is_from_exp = ini is not None and str(getattr(ini, "method", "") or "") == "from_experiment"

    # Each sourced parameter -> ('used', DataRef) | ('measure', name). A ``used:`` edge carries its own WHERE, so it resolves independently of from_experiment; a bare ``measure:`` needs the from_experiment source that supplies its WHERE.
    wanted: dict = {}
    declared_shapes: dict = {}
    param_sets = [getattr(getattr(experiment, "dynamics", None), "parameters", None)]
    param_sets += [getattr(c, "parameters", None) for c in network_couplings(getattr(experiment, "network", None)).values()]
    for ps in param_sets:
        for key, p in keyed_items(ps, "parameters"):
            nm = getattr(p, "name", None) or key
            if not nm or nm in wanted:
                continue
            used = getattr(p, "used", None)
            if used is not None and not is_local_ref(used):
                wanted[nm] = ("used", used)
                declared_shapes[nm] = getattr(p, "shape", None)
            elif is_from_exp:
                m = str(getattr(p, "measure", "") or "")
                if m:
                    wanted[nm] = ("measure", m)
    if not wanted:
        return None

    # What a bare ``measure:``, and a ``used:`` naming neither an experiment nor an iri, is read from: the enclosing from_experiment source.
    source = getattr(ini, "source_experiment", None) if is_from_exp else None
    fallback = None if source is None else source_id_int(source)

    n_nodes = len(experiment.network.nodes) if experiment.network.nodes else None
    sizes = dynamics_sizes(experiment.dynamics) if getattr(experiment, "dynamics", None) is not None else {}
    point = str(getattr(ini, "source_point", "") or "endpoint") if is_from_exp else "endpoint"
    # 'branch' has no single point for a parameter value; settle to the endpoint.
    settle = -1 if point in ("", "endpoint", "branch") else int(point)

    def _fit_declared_shape(arr, shape_decl, pname, spec, n_nodes):
        """The sourced array in the shape the parameter declares, or a refusal naming both.

        A declared shape that is not checked is not a declaration. An algorithm writes a tuned weight twice -- as the observation the tuning measured, which keeps the monitor's leading axis, and as ``estimate__<param>``, which is the operating point on a labelled node axis -- so binding the first where the second was meant hands the model a ``(1, n)`` where it declared ``(n,)``. Unchecked, that inflates the model's mode axis and fails several layers down inside the solver's output assembly, in a message naming neither the parameter nor the experiment it came from.

        The declared shape is sized by the one shape reader (:func:`tvbo.specify.elaboration.shapes.resolve_shape`), with the network's node count and the dynamics' sizes; without a node count a shape naming ``n_nodes`` is not checked. Size-one axes are dropped only when doing so lands exactly on the declared shape, which is unambiguous and lossless. Anything else raises.
        """
        if not shape_decl or (n_nodes is None and "n_nodes" in (shape_terms(shape_decl) or ())):
            return arr
        want = str(shape_decl).strip()
        expected = resolve_shape(want, owner=f"Parameter {pname!r}", sizes=sizes, n_nodes=n_nodes)
        if arr.shape == expected:
            return arr
        if [d for d in arr.shape if d != 1] == [d for d in expected if d != 1]:
            return arr.reshape(expected)
        raise ValueError(
            f"Parameter {pname!r} declares shape {want}, {expected}, but its `used:` reference "
            f"{spec} resolves to an array of shape {arr.shape}. "
            f"An algorithm records a tuned parameter twice: as the observation it measured, which keeps a leading "
            f"monitor axis, and as `estimate__<param>`, which is the operating point on a labelled node axis. "
            f"Bind `output: estimate__{pname}` rather than the observation."
        )

    def _node_dims(da):
        labelled = [d for d in da.dims if str(d).startswith("node")]
        if labelled:
            return labelled
        if n_nodes is not None:
            by_size = [d for d in da.dims if da.sizes[d] == n_nodes]
            if by_size:
                return by_size[:1]
        return [da.dims[-1]]

    out = {}
    for pname, (kind, spec) in wanted.items():
        if kind != "used":
            continue
        da = _dref.resolve_dataref(
            spec,
            results_root=results_root,
            fallback_experiment=fallback,
            **experiment.reference_context(),
        )
        out[pname] = jnp.asarray(_fit_declared_shape(np.asarray(da.values), declared_shapes.get(pname), pname, spec, n_nodes))

    # Legacy ``measure:`` params all share the one from_experiment source — locate and open it ONCE, then settle each to the operating point and reconcile labelled node axes. WHERE is the source; the swept dims settle positionally (source_point).
    measures = [(p, s) for p, (k, s) in wanted.items() if k == "measure"]
    if measures:
        if fallback is None:
            raise ValueError("initial_state.method=from_experiment requires source_experiment")
        ds = xr.open_dataset(_source_result(experiment, results_root, fallback), engine="h5netcdf")
        try:
            refuse_whole_run_source(ds, fallback)
            for pname, measure in measures:
                da = ds[match_output(ds.data_vars, measure)]
                node_dims = _node_dims(da)
                for d in [d for d in da.dims if d not in node_dims]:
                    da = da.isel({d: settle})  # settle swept dims to the operating point
                da = da.load()
                if any(d in da.coords for d in node_dims):
                    labels, amap = experiment.node_order()
                    da = reconcile_by_label(da, amap, labels, node_dims=node_dims)
                out[pname] = jnp.asarray(da.values)
        finally:
            ds.close()
    return out


def sourced_stimuli(experiment, results_root=None):
    """Resolve each sourced data-driven stimulus's recording, keyed by event name, for the run.

    A stimulus event whose ``data`` parameter carries a ``used:`` DataRef plays another run's recorded output instead of a file (``dataLocation``). The reference is resolved here, on the Python side where ``results_root`` and the active subject are known, so a per-subject run plays its own subject's recording, and handed to the generated run as ``stimulus_data`` rather than inlined into the code, which is what lets one rendered script serve every subject.

    A stimulus that declares no ``channel`` plays the recording's columns at the nodes themselves, so they are laid out on the network's nodes by name (:func:`tvbo.specify.sources.node_order.on_node_order`); a declared ``channel`` picks columns by their stored position, which the recording then keeps.

    The recording is laid out ``(trial, sample, channel)``: size-one axes are dropped and the remaining ones kept in the order the source stored them, a leading trial axis first when there are three. A one- or two-axis recording is a single trial. Returns ``None`` when no stimulus sources its samples.
    """
    from tvbo.specify.sources import dataref as _dref

    out: dict = {}
    for name, ev in keyed_items(getattr(experiment, "events", None), "events"):
        params = dict(ev.parameters) if getattr(ev, "parameters", None) else {}
        ref = getattr(params.get("data"), "used", None)
        if ref is None:
            continue
        context = experiment.reference_context()
        if "channel" in params:
            context["node_order"] = None
        da = _dref.resolve_dataref(ref, results_root=results_root, **context)
        arr = np.asarray(da.values, dtype=float)
        arr = arr.reshape([n for n in arr.shape if n != 1])
        if arr.ndim > 3:
            raise ValueError(
                f"stimulus {name!r}: its `data` reference resolves to an array of shape {da.shape} with "
                f"{arr.ndim} non-trivial axes; a recording to play is (trial, sample, channel) at most. Slice it "
                f"with the reference's `sel:`."
            )
        arr = arr.reshape((1,) * (3 - arr.ndim) + arr.shape) if arr.ndim < 3 else arr
        n_seeds = _seed_count(experiment)
        if n_seeds is not None and n_seeds > arr.shape[0] > 1:
            raise ValueError(
                f"stimulus {name!r}: the random-seed axis has {n_seeds} members but the recording holds "
                f"{arr.shape[0]} trials, and seed i plays trial i. Record at least as many trials as seeds."
            )
        out[str(getattr(ev, "name", None) or name)] = arr
    return out or None


def _seed_count(experiment):
    """Number of seeds an exploration's ``execution.random_seed`` axis declares, or ``None`` without one."""
    for expl in as_list(getattr(experiment, "explorations", None)):
        for key, axis in keyed_items(getattr(expl, "space", None), "space"):
            if str(getattr(axis, "parameter", None) or key) != "execution.random_seed":
                continue
            values = getattr(axis, "explored_values", None)
            if values:
                return len(list(values))
            dom = getattr(axis, "domain", None)
            if dom is not None and getattr(dom, "n", None):
                return int(dom.n)
    return None


def sourced_axes(experiment, results_root=None):
    """Resolve the ``used:`` DataRefs of the exploration axes to arrays, keyed for the run.

    An axis's ``values`` and an ``ExplorationAxis.builder`` argument may source a labelled array from another experiment with ``used:``, such as a fit's per-node vectors to sweep or the operating-point Lyapunov vector a control-mask builder needs. Each is resolved here, on the Python side where ``results_root`` and the network are available, through the one shared ``DataRef`` path (:mod:`tvbo.specify.sources.dataref`), and handed to the generated run as ``builder_data={'<axis>': points, '<axis>::<arg>': array}`` (looked up at runtime by ``_bdv``), so the array is never inlined into the emitted code. An axis's ``values`` give its points along their leading axis (:func:`axis_points`). Returns ``None`` when no axis sources a value.
    """
    values, arguments = axis_references(getattr(experiment, "explorations", None))
    out = {key: np.asarray(_resolved(experiment, ref, results_root).values) for key, ref in arguments}
    out |= {key: axis_points(key, axis_reference(experiment, ref, results_root)) for key, ref in values}
    return out or None


def sourced_loss_arguments(experiment, results_root=None, taken=()):
    """Resolve each optimization loss argument's ``used:`` DataRef to an array keyed by the argument's name, the runtime input the generated loss reads from its kwargs; ``None`` when no loss sources one.

    Each of these would hand a loss the wrong array, so each is refused: a local reference (one of this experiment's own outputs, which the loss reads as ``value: observations.<name>``), an argument name that two different references share, and a name in *taken*, the inputs the run passes under their own names.
    """
    from tvbo.specify.sources.references import is_local_ref

    refs: dict = {}
    for name, ref in experiment.loss_references():
        if is_local_ref(ref):
            raise ValueError(
                f"loss argument {name!r} reads one of this experiment's own outputs through `used:`; declare it as `value: observations.<name>`."
            )
        if name in taken:
            raise ValueError(
                f"loss argument {name!r} has the name of an input the run passes itself; give the argument another name."
            )
        if refs.setdefault(name, ref) != ref:
            raise ValueError(f"loss argument {name!r} reads two different references; give each its own name.")
    return {name: np.asarray(_resolved(experiment, ref, results_root).values) for name, ref in refs.items()} or None


def _resolved(experiment, ref, results_root=None):
    """Resolve one ``used:`` DataRef to its labelled array, laid out on the model's nodes by name (:meth:`SimulationExperiment.reference_context`)."""
    from tvbo.specify.sources import dataref as _dref

    return _dref.resolve_dataref(ref, results_root=results_root, **experiment.reference_context())


def axis_reference(experiment, ref, results_root=None):
    """Resolve the ``values`` reference of an exploration axis to its labelled array, each point's nodes laid out on the model's by name (:func:`tvbo.specify.sources.node_order.on_node_order`).

    The leading axis gives the points (:func:`axis_points`), so an array with no other axis keeps its stored order, also where its points are named like nodes, unless the reference asks for ``by_label``: a zipped axis pairs its points with these by position.
    """
    from tvbo.specify.sources import dataref as _dref
    from tvbo.specify.sources.node_order import on_node_order, reconcile_mode
    from tvbo.specify.sources.references import reference_text

    da = _dref.resolve_dataref(ref, results_root=results_root, reconcile=False, **experiment.reference_context())
    mode = reconcile_mode(ref)
    if mode is None and da.ndim < 2:
        return da
    return on_node_order(da, mode, experiment.node_order, reference_text(ref))
