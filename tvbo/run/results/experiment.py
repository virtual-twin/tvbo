"""The result of one experiment on any tool: its trajectory, observations, sweeps, fits and continuations, saved to one labelled container."""

import copy
import json
import logging
import os
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import xarray as xr

from tvbo.generate.printing.expressions import declared_observation_coords
from tvbo.run.results.exploration import ExplorationResult
from tvbo.run.results.grid import _is_partial_shard
from tvbo.run.results.io import write_container, write_dataset_description
from tvbo.run.results.labels import _PLACEHOLDER_AXIS, _axis_labels, _node_array_dims
from tvbo.run.results.observations import _known_observation_dims, _unwrap_observation
from tvbo.run.results.optimization import OptimizationResult, _jax_array
from tvbo.run.results.simulation import SimulationResult
from tvbo.run.results.stimuli import stimulus_signals
from tvbo.run.results.timeseries import trajectory
from tvbo.run.results.tuning import AlgorithmResult, _algo_tuned_params, _last_window_attrs
from tvbo.specify.elaboration.dims import NODE_AXES
from tvbo.specify.elaboration.outputs import RESULT_SECTIONS, container_name, placeholder_dims
from tvbo.specify.pytree import Bunch
from tvbo.specify.units.declared import experiment_units

logger = logging.getLogger(__name__)


class _ContainerVariables(dict):
    """The variables of one result container by name, each written once: a second write to a name it already holds is two outputs claiming one name, refused by that name, where a plain dict would keep the later and drop the earlier without a word. :meth:`relabel` replaces a variable by the same output with new labels."""

    def __setitem__(self, name, value):
        if name in self:
            raise ValueError(
                f"two outputs of this run are written to the result container under one name, {name!r}; the second would replace the first. Rename one of the outputs the experiment declares."
            )
        super().__setitem__(name, value)

    def update(self, other=(), /, **named):
        for name, value in dict(other, **named).items():
            self[name] = value

    def relabel(self, name, value):
        """Replace the variable *name* by *value*, the same output with new labels."""
        if name not in self:
            raise KeyError(name)
        super().__setitem__(name, value)


class ExperimentResult:
    """Result from a complete experiment run.

    Mirrors the SimulationExperiment schema structure: integration, algorithms, optimizations, explorations, continuations. A run's result is built by `tvbo.run.results.build.experiment_result`, and anything else the run reported is an attribute under its name.

    Attributes:
    ----------
    integration : SimulationResult or None
        Primary simulation output with its observations and transient.
    algorithms : dict
        Algorithm results keyed by name.
    optimizations : dict
        Optimization results keyed by name.
    explorations : dict
        Exploration results keyed by name.
    continuations : dict
        Bifurcation/continuation results keyed by name.
    data_sources : dict
        External/empirical data (not from simulations).
    name : str or None
        Experiment name.
    source : SimulationExperiment or None
        Back-reference to input specification.
    """

    _output_sections = frozenset(RESULT_SECTIONS.values())

    def __init__(
        self,
        integration=None,
        explorations=None,
        algorithms=None,
        optimizations=None,
        continuations=None,
        inferences=None,
        data_sources=None,
        name=None,
        source=None,
        **kwargs,
    ):
        self._extras = kwargs
        self.integration = integration
        self.explorations = explorations or {}
        self.algorithms = algorithms or {}
        self.optimizations = optimizations or {}
        self.continuations = continuations or {}
        self.inferences = inferences or {}
        self.data_sources = data_sources or {}
        self.name = name
        self.source = source
        if integration is not None:
            integration._source = self

    # Singular-to-plural aliases for back-compat with docs/notebooks that access result.exploration.X / result.optimization.X / etc.
    _singular_aliases = {singular: plural for singular, plural in RESULT_SECTIONS.items() if singular != plural}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        # Check extras first
        if name in self._extras:
            return self._extras[name]
        # Singular -> plural alias (e.g. result.exploration -> result.explorations)
        plural = self._singular_aliases.get(name)
        if plural is not None:
            val = self.__dict__.get(plural)
            if val is not None:
                return val
        # Delegate to integration for backward compat (result.data, result.time, etc.)
        integration = self.__dict__.get("integration")
        if integration is not None and hasattr(integration, name):
            return getattr(integration, name)
        # Delegate to single continuation (bifurcation results)
        continuations = self.__dict__.get("continuations", {})
        if continuations and len(continuations) == 1:
            cont = next(iter(continuations.values()))
            if hasattr(cont, name):
                return getattr(cont, name)
        raise AttributeError(f"'ExperimentResult' has no attribute '{name}'")

    def __contains__(self, key):
        if key in self._output_sections:
            val = getattr(self, key, None)
            return val is not None and val != {}
        return key in self._extras

    def _recorded_observation_names(self) -> set:
        """Observation names to persist: leaves plus anything flagged ``record``.

        An observation is recorded when it is either explicitly ``record: true`` or *terminal* — not consumed as a ``source`` by another observation or by an optimization loss. ``record: false`` always drops it. This keeps final results (a fitted FC, an effective-frequency map) while omitting intermediates (a raw BOLD feeding an FC, an FC feeding a loss), which are recomputable from the recipe in the sidecar. Falls back to keeping every observation when the experiment carries no observation definitions.
        """
        exp = self.source
        obs_defs = getattr(exp, "observations", None) or {}
        present = set(getattr(self, "observations", None) or {})
        if not obs_defs:
            return present
        consumed: set = set()

        def _mark(ref):
            s = str(getattr(ref, "name", ref))
            if s in obs_defs:  # bare observation name
                consumed.add(s)
            elif s.startswith("observations."):  # observations.<name>[.data]
                base = s.split(".")[1]
                if base in obs_defs:
                    consumed.add(base)

        for o in obs_defs.values():
            for src in getattr(o, "source", None) or []:
                _mark(src)
        for opt in (getattr(exp, "optimizations", None) or {}).values():
            loss = getattr(opt, "loss", None)
            for arg in (getattr(loss, "arguments", None) or {}).values():
                if getattr(arg, "value", None) is not None:
                    _mark(arg.value)

        keep = set()
        for name, o in obs_defs.items():
            rec = getattr(o, "record", None)
            if rec is True:
                keep.add(name)
            elif rec is False:
                continue
            elif name not in consumed:
                keep.add(name)
        return keep & present if present else keep

    def _cohort_subject_states(self):
        """Unstack an on-device cohort into per-subject tuned states, or None.

        The on-device cohort driver (``dataset.batch_mode == on_device``) returns ONE batched tuned state per algorithm — a leading subject axis over the whole cohort — instead of a per-subject :class:`AlgorithmResult`, plus the cohort's ``subject_ids``. Every array leaf carries the subject axis at position 0, so slicing it apart yields one per-subject state, saved exactly like the per-subject fan-out (one result per subject). Returns ``(subject_ids, [{algo_name: per_subject_AlgorithmResult}, ...])``, or ``None`` for an ordinary run so the normal single-result save path runs.
        """
        algos = self.algorithms or {}
        batched = [(n, a) for n, a in algos.items() if getattr(a, "cohort_state", None) is not None]
        if not batched:
            return None
        subject_ids = list(getattr(batched[0][1], "subject_ids", None) or [])
        if not subject_ids:
            raise ValueError(
                "On-device cohort result carries a batched cohort_state but no subject_ids "
                "to split it by. Every leaf is a (n_subjects, ...) batch, so without the "
                "cohort's subject ids it cannot be written as per-subject results."
            )
        per_subject = []
        for i in range(len(subject_ids)):
            algos_i = {}
            for name, algo in batched:
                state_i = jax.tree_util.tree_map(
                    lambda x, _i=i: x[_i] if hasattr(x, "ndim") else x,
                    algo.cohort_state,
                )
                algos_i[name] = AlgorithmResult(name=name, state=state_i)
            per_subject.append(algos_i)
        return subject_ids, per_subject

    def _save_per_subject(self, out_dir, cohort, compress, record_only):
        """Persist an on-device cohort as one ``sub-<id>_..._result`` per subject.

        Mirrors the per-subject fan-out: each subject file carries only that subject's tuned parameters (``estimate__<param>``) — on-device tuning produces per-subject parameters, not a per-subject trajectory, so the shared base run's observations/integration are not duplicated per subject.
        """
        subject_ids, per_subject = cohort
        src = self.source
        if src is None:
            raise ValueError(
                "Cannot save an on-device cohort without a source experiment: the "
                "per-subject result stem (sub-<id>_...) comes from the source's "
                "_active_subject, so every subject would overwrite the same file."
            )
        _saved_active = getattr(src, "_active_subject", None)
        written = []
        try:
            for sid, algos_i in zip(subject_ids, per_subject, strict=True):
                src._active_subject = str(sid)  # drives the sub-<id>_ result stem
                view = copy.copy(self)
                view.algorithms = algos_i
                view.integration = None
                view.observations = Bunch()
                view.explorations = {}
                view.optimizations = {}
                view.continuations = {}
                written += ExperimentResult.save(view, out_dir, compress=compress, record_only=record_only)
        finally:
            src._active_subject = _saved_active
        return written

    def save(self, out_dir, compress: bool = True, record_only: bool = True):
        """Persist the run as one keyed HDF5 result plus a YAML provenance sidecar.

        Writes ``<prefix>_result.h5`` — a single xarray ``Dataset`` where every output is a data-variable and the sweep parameters are shared coordinates (a full run is gridded; a sharded run keeps the flat, self-describing ``point`` dim that reassembles by value) — and ``<prefix>_result.yaml``, the frozen experiment spec. ``<prefix>`` is the experiment's BIDS-style key-value name (``[sub-<id>_][ses-<label>_]exp-<id>_model-<name>``, :meth:`SimulationExperiment.get_result_stem`). The **same** artifact is produced by a local run and by the HPC gather pass, so they are interchangeable. Returns the written paths.

        The sidecar carries the frozen spec plus a connectome companion (``<stem>_network.h5``), so the result reloads without its original data sources. Writing it is not guarded: it is half of what this method promises, and a swallowed failure returned an ``.h5`` with no ``.yaml``, which the caller met much later as an unrelated error.

        An on-device cohort run fans here into one per-subject result (see :meth:`_save_per_subject`), mirroring the per-subject workflow fan-out.
        """
        _cohort = self._cohort_subject_states()
        if _cohort is not None:
            return self._save_per_subject(out_dir, _cohort, compress, record_only)

        os.makedirs(out_dir, exist_ok=True)

        _san = container_name

        _labels_cache: list = []

        def _node_labels():
            """RESOLVED node labels, shared by every per-node array this method writes.

            Hydrates ``bids:`` placeholders (``region_<i>``) so a consumer reconciles them all the same way. Resolved on FIRST USE and memoized: hydration can hit the filesystem, and a container holding no per-node array must not pay for a lookup it never reads. Emptiness is tested by length, since a label array has no truth value.
            """
            if not _labels_cache:
                _get = getattr(self.source, "_resolve_model_node_labels", None)
                raw = _get() if callable(_get) else None
                if raw is None or len(raw) == 0:
                    raw = getattr(getattr(self.source, "network", None), "node_labels", None)
                _labels_cache.append([str(lbl) for lbl in raw] if raw is not None and len(raw) else None)
            return _labels_cache[0]

        def _with_node_labels(da):
            """*da* with the node labels on whichever of its axes is a node axis (:func:`_axis_labels`)."""
            return da.assign_coords(_axis_labels([str(d) for d in da.dims], da.shape, nodes=_node_labels()))

        def _node_count():
            """How many node labels :func:`_node_labels` resolves, for a size-checked :func:`_node_array_dims`."""
            return len(_node_labels() or ())

        _coords_cache: list = []

        def _observed(obs_name, da):
            """*da*, the array observation *obs_name* returned, with the coordinates the observation declares (:func:`declared_observation_coords`), resolved once."""
            if not _coords_cache:
                _coords_cache.append(declared_observation_coords(self.source))
            from tvbo.run.analysis.analysis_io import with_coordinates

            return with_coordinates(f"observation {str(obs_name)!r}", da, _coords_cache[0].get(str(obs_name), {}))

        # ── collect every output as a data-variable ──────────────────────────
        by_output = _ContainerVariables()
        for expl_name, expl in (self.explorations or {}).items():
            # ExplorationResult labels every observation as a DataArray at construction (grid and warm-start alike), so this stays uniform.
            for obs_name, da in (getattr(expl, "observations", None) or {}).items():
                if da is not None and hasattr(da, "dims"):
                    by_output[(_san(expl_name), _san(obs_name))] = _observed(obs_name, da)
            # An array-valued axis's materialised points ride along as ``axis_points__<axis>``, aligned with the grid dim of the same name and labelled on their node axes. Written for every run, shards included — the gather pass recognises the reserved prefix and carries the sidecar past its point-concat — so the reassembled artifact is as self-describing as a local one.
            _shard = _is_partial_shard(expl)
            for ax_label, da in (getattr(expl, "axis_points", None) or {}).items():
                if da is not None and hasattr(da, "dims"):
                    da = _with_node_labels(da)
                    if _shard:
                        # On the flat shard form the axis name is a per-point COORDINATE, and a same-named sidecar dim would silently displace it — the very coordinate reassembly pivots on. The reserved suffix keeps them apart; the gather pass renames it back once the axis is a real dimension.
                        da = da.rename({da.dims[0]: f"{da.dims[0]}__point"})
                    by_output[(_san(expl_name), f"axis_points__{_san(ax_label)}")] = da
            if getattr(expl, "results", None) is not None:
                by_output[(_san(expl_name), "results")] = _with_node_labels(expl.as_grid())
        outputs = [o for _, o in by_output]
        data_vars = _ContainerVariables()
        for (e, o), da in by_output.items():
            data_vars[o if outputs.count(o) == 1 else f"{e}__{o}"] = da

        # Experiments that produce observations/optimizations without an exploration sweep (e.g. a per-subject FC fit) still carry data to persist: the derived observations (simulated + reconciled empirical FC) and the fit outcome (fitted parameters, final loss, loss trajectory). Coerce to float and skip anything non-numeric so the HDF5 write never trips on Python objects.
        def _numeric_da(name, arr, dims=None):
            """*arr* as a float ``DataArray``, or None when it holds nothing numeric.

            ``dims`` are the caller's DECLARED axis names, used when the value carries none of its own: an unnamed axis is only selectable positionally, so a per-node fit result would otherwise arrive keyed on nothing.
            """
            if arr is None:
                return None
            try:
                arr = _jax_array(arr)
                a = np.asarray(getattr(arr, "values", arr), dtype=float)
            except (ValueError, TypeError):
                try:  # jax/0-d scalar wrapped as object
                    a = np.asarray(float(arr), dtype=float)
                except (ValueError, TypeError):
                    return None
            if a.dtype == object or a.size == 0:
                return None
            if a.ndim == 0:
                return xr.DataArray(a)
            # An already-labelled value keeps its own dims and coords: observations are named at construction (`_observation_dataarray`), and re-deriving names here, from shape alone, could only contradict them.
            if getattr(arr, "dims", None) and len(arr.dims) == a.ndim:
                return xr.DataArray(a, dims=[str(d) for d in arr.dims], coords=getattr(arr, "coords", None))
            if dims and len(dims) == a.ndim:
                dims = [str(d) for d in dims]
                # Labels are asked for only when one of the declared axes is a node axis, so an array with none never pays for resolving them.
                nodes = _node_labels() if any(d in NODE_AXES for d in dims) else None
                return xr.DataArray(a, dims=dims, coords=_axis_labels(dims, a.shape, nodes=nodes))
            # No declared axes: an honest placeholder. A length matching the node count is not evidence of a node axis — a four-sample trace in a four-node network has the same shape — and a guess that lands wrong paints a brain map with the wrong region's value while looking labelled.
            return xr.DataArray(a, dims=placeholder_dims(name, a.ndim))

        # An analysis observation (a Fisher curve, a gradient) is a bare array with no dims, so it goes through _numeric_da rather than being dropped by the labelled-only guard.
        integ_obs = getattr(self.integration, "observations", None) if self.integration is not None else None
        # An observation declared `record: false` is an intermediate the recipe says not to store, on the base run's copy as on the declared one.
        _unrecorded = (
            {
                str(n)
                for n, o in (getattr(self.source, "observations", None) or {}).items()
                if getattr(o, "record", None) is False
            }
            if record_only
            else set()
        )
        if integ_obs and hasattr(integ_obs, "items"):
            for obs_name, obs in integ_obs.items():
                if str(obs_name) in _unrecorded:
                    continue
                da = _unwrap_observation(obs)
                if da is not None and not hasattr(da, "dims"):
                    da = _numeric_da(f"integration__{_san(obs_name)}", da)
                if da is not None and hasattr(da, "dims"):
                    data_vars[f"integration__{_san(obs_name)}"] = da

        def _numeric_leaves(prefix, obj, dims=None):
            """Yield (var_name, DataArray) for the numeric leaves of a nested pytree.

            An underscore-prefixed key is the backend's own scaffolding rather than a result: a solver's parameter pytree carries its step size, its history indices and its stage bookkeeping beside the values it fitted, and writing those into the container states them as outcomes of the run. One of them is a subtree named ``time``, which no group in the result tree can be called, because the container's ``time`` coordinate is inherited by every group.
            """
            leaf = _numeric_da(prefix.rsplit("__", 1)[-1], obj, dims=dims)
            if leaf is not None:
                yield prefix, leaf
                return
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if str(k).startswith("_"):
                        continue
                    yield from _numeric_leaves(f"{prefix}__{_san(k)}", v)
            elif isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj):
                    yield from _numeric_leaves(f"{prefix}__{i}", v)

        def _numbered(da, dim, numbers):
            """*da* with its counting axis *dim* labelled by *numbers*, the optimizer step or algorithm iteration each of its records was taken at, where the result holds them for exactly its records. Any other array is returned as it is, and its axis is numbered by position when the container is written."""
            if numbers is None or dim not in da.dims or da.sizes[dim] != len(numbers):
                return da
            return da.assign_coords({dim: np.asarray(numbers)})

        def _own_axes(name, array, lead, own=None):
            """The axis names of *array*: *lead*, then *own*, the axes of one of its entries, none where it holds one value per entry of *lead*, which is broadcast over *own*, or a placeholder (:func:`placeholder_dims`) for each axis behind *lead* where *own* is None or, with a warning naming both, where *array*'s rank is neither, so a finished result is still written."""
            if own is not None and np.ndim(array) not in (len(lead), len(lead) + len(own)):
                logger.warning(
                    "%r lies on %s, with %s in front, but its stored value has shape %s; it is stored on placeholder axes.",
                    name,
                    tuple(own),
                    lead,
                    np.shape(array),
                )
                own = None
            if own is None:
                return lead + placeholder_dims(name, np.ndim(array) - len(lead))
            return lead + (tuple(own) if np.ndim(array) > len(lead) else ())

        def _multistart_vars(prefix, starts, parameter_dims):
            """The container variables of a multi-start fit (`tvbo.generate.backends.tvboptim.fitting.starts_result`) and of a refinement from the points of a front (`seeded_fits_result`), every fit on a ``start`` and a ``repetition`` axis.

            Named as a single fit's are, so a reader binds the same keys with two more axes in front: ``loss_trajectory`` (start, repetition, step), ``final_loss`` (start, repetition), ``fitted__<keypath, dotted path joined by __>`` and ``history__<keypath>`` with the parameter's own axes after them, ``start__<keypath>`` (start, ...), with the parameter's own axes or none where one value per start is broadcast over them (`tvbo.generate.backends.tvboptim.fitting.lane_state`), and the position of the fit with the lowest final loss as ``selected_start`` and ``selected_repetition``. That fit's own values are stored again as ``selected__<keypath>`` with the parameter's own axes alone, so another experiment can source them through ``used:``, which selects by name and cannot know the position before the run. A record that holds each fit's observations at its fitted parameters stores them as ``final__<observation>`` (start, repetition, ...). A parameter's own axes are those *parameter_dims* gives its keypath, an observation's those it is declared or followed on.
            """
            lanes = ("start", "repetition")
            named = {
                "loss_trajectory": (starts.loss_trajectory, lanes + ("step",)),
                "final_loss": (starts.final_loss, lanes),
                "selected_start": (starts.selected[0], None),
                "selected_repetition": (starts.selected[1], None),
            }
            fitted = starts.get("fitted", {})
            for group, by_path, lead, separator, own in (
                ("fitted", fitted, lanes, "__", parameter_dims),
                (
                    "selected",
                    {path: np.asarray(values)[tuple(starts.selected)] for path, values in fitted.items()},
                    (),
                    "__",
                    parameter_dims,
                ),
                ("final", starts.get("final", {}), lanes, "__", _known_dims()),
                ("history", starts.get("history", {}), lanes + ("step",), ".", parameter_dims),
                ("start", starts.get("start", {}), ("start",), ".", parameter_dims),
            ):
                for path, values in by_path.items():
                    named[f"{group}__{_san(path).replace('.', separator)}"] = (
                        values,
                        _own_axes(_san(path), values, lead, own.get(path)),
                    )
            out = {}
            for field, (values, dims) in named.items():
                da = _numeric_da(field, values, dims=dims)
                if da is not None:
                    out[f"{prefix}__{field}"] = da
            return out

        keep_obs = self._recorded_observation_names() if record_only else set(getattr(self, "observations", None) or {})
        for obs_name, obs in (getattr(self, "observations", None) or {}).items():
            if obs_name not in keep_obs:
                continue
            key = f"observation__{_san(obs_name)}"
            # Flatten via _numeric_leaves, not _numeric_da: an observation may return a nested pytree (e.g. a per-hemisphere wave metric {lh:{...}, rh:{...}}), which _numeric_da drops whole (np.asarray(dict) raises → None → silently unsaved). For an array value _numeric_leaves yields the single leaf unchanged, so this is a superset — the same flattening already used for optimization fitted params.
            for var, da in _numeric_leaves(key, _unwrap_observation(obs)):
                data_vars[var] = _observed(obs_name, da) if var == key else da
        _dims_cache: list = []

        def _known_dims():
            """The axis names of each observation whose axes are known, resolved once and shared by both fit-outcome writers below."""
            if not _dims_cache:
                _dims_cache.append(_known_observation_dims(self.source))
            return _dims_cache[0]

        def _write_fit_observations(observations, prefix_for, attrs=None):
            """Persist a fit's observations under ``prefix_for(name)``: what the evaluation achieved (simulated FC + reconciled empirical target) and, for a tuning algorithm, what its loop computed over the window the last iteration read.

            Saving these makes the fit OUTCOME legible from the artifact, not only the tuned parameters. Each keeps the axes it is declared or followed on, so a per-node result lands on a labelled `node` axis like the `estimate__` params beside it rather than an unnamed one. *attrs* is written on every variable of the call, for a group whose name does not say which point of the run it describes.
            """
            for obs_name, obs in (observations or {}).items():
                for var, da in _numeric_leaves(
                    prefix_for(obs_name), _unwrap_observation(obs), dims=_known_dims().get(str(obs_name))
                ):
                    da = _observed(obs_name, da) if var == prefix_for(obs_name) else da
                    data_vars[var] = da.assign_attrs(attrs) if attrs else da

        for opt_name, opt in (self.optimizations or {}).items():
            opt_prefix = f"optimization__{_san(opt_name)}"
            others = set(data_vars)
            # The loss trajectory and the wall-clock seconds are one value per saved optimization step, on a `step` axis a convergence panel selects on, as the algorithms' `iteration` history is beside them, labelled below with the step each was saved at; `stopped_at` is written only when a wall-time budget stopped the fit.
            for field, field_dims in (
                ("wall_time", ("step",)),
                ("stopped_at", None),
                ("final_loss", None),
                ("loss_trajectory", ("step",)),
            ):
                da = _numeric_da(field, getattr(opt, field, None), dims=field_dims)
                if da is not None:
                    data_vars[f"{opt_prefix}__{field}"] = da
            starts = getattr(opt, "_extras", {}).get("starts")
            fitted = getattr(opt, "fitted_params", None)
            parameter_dims = getattr(opt, "_extras", {}).get("parameter_dims") or {}
            if starts is not None:
                data_vars.update(_multistart_vars(opt_prefix, starts, parameter_dims))
            elif fitted is not None:
                # What the fit fitted, each free parameter on its own axes; the rest of the state it hands back is the start it was given or the solver's scaffolding.
                flat = OptimizationResult._flatten_params(fitted)
                for path in (p for p in parameter_dims if p in flat):
                    da = _numeric_da(_san(path), flat[path], dims=_own_axes(_san(path), flat[path], (), parameter_dims[path]))
                    if da is not None:
                        data_vars[f"{opt_prefix}__fitted__{_san(path).replace('.', '__')}"] = da
            # The path the fit walked, stacked per parameter so the artifact carries the trajectory and not only its endpoint, on the same `step` axis the loss trajectory uses so a panel can draw loss and parameters against each other. It shares `_get_param_trajectories` with the parameter plot — a second walk would name different parameters for one fit, since the state a fit hands back is an object pytree that only that walk descends — and skips the solver's `_`-prefixed bookkeeping, which is scaffolding rather than a fitted result.
            _trajectories = getattr(opt, "_get_param_trajectories", None)
            for traj_name, traj_arr in (_trajectories() if callable(_trajectories) else {}).items():
                if any(seg.startswith("_") for seg in str(traj_name).split(".")):
                    continue
                traj_da = _numeric_da(
                    _san(traj_name),
                    traj_arr,
                    dims=_own_axes(_san(traj_name), traj_arr, ("step",), parameter_dims.get(traj_name)),
                )
                if traj_da is not None:
                    data_vars[f"{opt_prefix}__history__{_san(traj_name)}"] = traj_da
            for obs_name, stacked in (getattr(opt, "trajectory_observations", None) or {}).items():
                followed = _numeric_da(_san(obs_name), stacked, dims=("step",) + tuple(_known_dims().get(str(obs_name)) or ()))
                if followed is not None:
                    data_vars[f"{opt_prefix}__trajectory__{_san(obs_name)}"] = _observed(obs_name, followed)
            for key in set(data_vars) - others:
                data_vars.relabel(key, _numbered(data_vars[key], "step", getattr(opt, "steps", None)))
            # The `__observation__` infix keeps these clear of the sibling `optimization__<name>__final_loss` / `__fitted__*` keys, which share the prefix.
            _sim = getattr(opt, "simulation", None)
            _write_fit_observations(
                getattr(_sim, "observations", None),
                lambda n, _prefix=opt_prefix: f"{_prefix}__observation__{_san(n)}",
            )

        # A posterior joins the container like every other kind, bound as `inference__<name>__posterior__<param>` with its diagnostics per parameter; its parameters share ONE chain of draws, so those axes are bound by name rather than positionally, without which a joint plot of two marginals is an outer product rather than a scatter.
        _draw_dims = {1: ("draw",), 2: ("chain", "draw")}
        for inf_name, inf in (self.inferences or {}).items():
            for param, samples in (getattr(inf, "posterior", None) or {}).items():
                da = _numeric_da(_san(param), samples, dims=_draw_dims.get(np.ndim(samples)))
                if da is not None:
                    data_vars[f"inference__{_san(inf_name)}__posterior__{_san(param)}"] = da
            for param, stats in (getattr(inf, "diagnostics", None) or {}).items():
                if not hasattr(stats, "items"):
                    continue
                for stat, value in stats.items():
                    da = _numeric_da(_san(stat), value)
                    if da is not None:
                        data_vars[f"inference__{_san(inf_name)}__diagnostics__{_san(param)}__{_san(stat)}"] = da

        def _tracked_dims(shape, declared):
            """Axis names for one per-iteration record: the iteration it was taken at, then the axes of the value itself.

            The value's own axes come from the observation's declaration where it has one, and otherwise from the node axes a per-node vector or per-edge matrix implies — the same convention the ``estimate__`` parameters beside them use. None where neither answers, so the container falls back to positional names rather than naming an axis it cannot know.
            """
            rest = list(declared or ())
            if len(rest) == len(shape) - 1:
                return ("iteration", *rest)
            if len(shape) == 1:
                return ("iteration",)
            trailing = _node_array_dims(shape[1:], _node_count)
            return ("iteration", *trailing) if trailing else None

        for algo_name, algo in (self.algorithms or {}).items():
            post = getattr(algo, "post_tuning", None)
            _write_fit_observations(
                getattr(post, "observations", None) if post is not None else None,
                lambda n, _a=algo_name: f"algorithm__{_san(_a)}__{_san(n)}",
            )
            # An algorithm's `observations:` are what the recipe asks it to TRACK, so the container holds them per iteration and not only at the end: the tuned parameters its update rules write are recorded the same way and land beside them, which is what makes a fit's trajectory legible from the artifact rather than just its endpoint. The `history` segment is what puts them at `/algorithms/<name>/history/<track>` in the tree, one level below the post-tuning outputs they converge to.
            history = getattr(algo, "history", None)
            for track, value in history.items() if hasattr(history, "items") else ():
                key = f"algorithm__{_san(algo_name)}__history__{_san(track)}"
                shape = getattr(value, "shape", None)
                if not shape:
                    continue
                da = _numeric_da(key, value, dims=_tracked_dims(shape, _known_dims().get(str(track))))
                if da is not None:
                    data_vars[key] = _numbered(da, "iteration", getattr(algo, "_extras", {}).get("iterations"))
            # The loop's windowed observations, whole, as the last iteration read them.
            _write_fit_observations(
                getattr(algo, "_extras", {}).get("last_window"),
                lambda n, _a=algo_name: f"algorithm__{_san(_a)}__last_window__{_san(n)}",
                attrs=_last_window_attrs(_san(algo_name), algo),
            )
            # A best-iterate selection (Algorithm.selection) records which iteration the tuned state came from and the criterion value that chose it, a scalar for the run or one per stage under scope: stage; `stopped_at` is the iteration a wall-time budget (Algorithm.wall_time_budget) stopped the loop at, a scalar written only when it did.
            for field in ("selected_iteration", "selected_value", "stopped_at"):
                da = _numeric_da(field, getattr(algo, "_extras", {}).get(field), dims=("stage",))
                if da is not None:
                    data_vars[f"algorithm__{_san(algo_name)}__{field}"] = da

        # Persist each parameter an algorithm's update rules tune as ``estimate__<param>`` so a from_experiment warm-start can reload it as a prior location (point prior). Kept on LABELLED node axes (``node`` for vectors, ``node_i``+``node_j`` for per-edge matrices) — the same convention FC matrices use — so the consumer reconciles by label with the existing `.sel` path, no bespoke reindex. Container-layer only (values already live in AlgorithmResult.state) → no codegen change; parameters only, so it can't shadow a ``<sv>_final`` key; sourced from the algorithm that FITS each param (last-writer among fitting passes, see _algo_tuned_params), and an algorithm without introspectable rules persists nothing.
        tuned_by = _algo_tuned_params(self.source) if self.algorithms else {}
        if any(tuned_by.values()):  # nothing tuned → skip the flatten entirely
            estimates = {}
            for algo_name, algo in self.algorithms.items():
                fits = tuned_by.get(algo_name, set())
                for dotted, arr in OptimizationResult._flatten_params(getattr(algo, "state", None)).items():
                    param = dotted.rsplit(".", 1)[-1]
                    key = f"estimate__{_san(param)}"
                    if param not in fits:
                        continue
                    a = np.asarray(getattr(arr, "values", arr))
                    if a.dtype == object or a.size == 0:
                        continue
                    # Label per-node vectors / per-edge matrices so the consumer reconciles by label with `.sel`; anything else (scalar) stays unlabelled.
                    da = _numeric_da(key, a, dims=_node_array_dims(a.shape, _node_count))
                    if da is not None:
                        estimates[key] = da
            # Keyed by the parameter's last name segment, so a later fitting pass, or another group's parameter of that name, replaces an earlier one.
            data_vars.update(estimates)

        def _storable(da):
            """*da* in a dtype HDF5 accepts: an object column of labels becomes fixed-width text, so fold and Hopf markers survive the round trip.

            A missing entry becomes the empty string rather than the text ``"None"``, which would read back as a special point on every step of the branch, and text rather than bytes, so a consumer's ``== "hopf"`` still matches after the round trip.
            """
            if da.dtype != object:
                return da
            try:
                text = np.array(["" if v is None else str(v) for v in np.ravel(da.values)], dtype=str)
            except (TypeError, ValueError):
                return None
            return da.copy(data=text.reshape(da.shape))

        def _branch_vars(prefix, branch):
            """``(n_steps, variables)`` for one continuation branch stored under *prefix*, or None when it has no stepped dataset.

            The branch keeps its own ``step`` dimension, renamed ``<prefix>__step`` so several branches and the sweep grid coexist, and its coordinates (the continuation parameter, e.g. ``G``) become data variables beside its observables.
            """
            bds = branch.to_dataset()
            if "step" not in bds.sizes:
                return None
            step = f"{prefix}__step"
            bds = bds.rename({"step": step}).reset_coords()
            variables = {}
            for vname, da in bds.data_vars.items():
                stored = _storable(da)
                if stored is not None:
                    variables[f"{prefix}__{_san(vname)}"] = stored
            return bds.sizes[step], variables

        def _orbit_profile_vars(prefix, branch, n_steps):
            """The orbit waveforms of a *branch* of periodic solutions stored under *prefix*, as ``{"<prefix>__profile": [step, phase, var]}``; empty where the branch carries none for its *n_steps*.

            A backend that reconstructs the orbits attaches them as ``orbit_profiles``, resampled over one period, so the waveform of every state variable at every step is in the container.
            """
            if branch.orbit_profiles is None:
                return {}
            profiles = np.asarray(branch.orbit_profiles, dtype=float)
            if profiles.shape[0] != n_steps:
                return {}
            names = branch.states or [f"v{j}" for j in range(profiles.shape[2])]
            phase, var = f"{prefix}__phase", f"{prefix}__var"
            return {
                f"{prefix}__profile": xr.DataArray(
                    profiles,
                    dims=[f"{prefix}__step", phase, var],
                    coords={phase: np.linspace(0.0, 1.0, profiles.shape[1]), var: names},
                )
            }

        def _cycle_vars(prefix, branch):
            """The variables of *branch* stored under *prefix* (`_branch_vars`), with its orbit waveforms where it carries them; empty for a branch without a stepped dataset."""
            stepped = _branch_vars(prefix, branch)
            if stepped is None:
                return {}
            n_steps, variables = stepped
            return {**variables, **_orbit_profile_vars(prefix, branch, n_steps)}

        # Continuation branches (bifurcation results) persist through the SAME native Dataset — no per-figure array dump.
        for cont_name, bifres in (self.continuations or {}).items():
            cont_prefix = f"continuation__{_san(cont_name)}"
            branch = _branch_vars(cont_prefix, bifres)
            if branch is None:
                continue
            _, branch_vars = branch
            data_vars.update(branch_vars)

            # Periodic-orbit branches hang off the equilibrium branch in ``periodic_orbits`` and are stored under ``__po<n>__``, counted from 0, the cycles continued from one of them under ``__po<n>__<name>__``.
            for i, po in enumerate(bifres.periodic_orbits):
                po_prefix = f"{cont_prefix}__po{i}"
                data_vars.update(_cycle_vars(po_prefix, po))
                for below in po.periodic_orbits:
                    data_vars.update(_cycle_vars(f"{po_prefix}__{_san(below.name)}", below))

            # Codim-2 curves (fold, Hopf curves from a special point) hang off the equilibrium branch in ``codim2_curves``; each is stored under ``__<curve>__``, the name its backend gives it after its declared branch (`ContinuationAdapter.codim2_curve_name`), with both parameters under their own names.
            for curve in bifres.codim2_curves:
                data_vars.update(_cycle_vars(f"{cont_prefix}__{_san(curve.name)}", curve))

        # Spiking backends (Brian2) carry a raster in ``_extras["spikes"]`` — persist it so a spiking run reproduces from the container: per-population spike times + neuron indices as flat 1D variables (each population its own length), plus the population firing rates and sizes on a shared ``population`` axis, and the run window in the Dataset attrs. General to any spiking run; guarded on the presence of spikes.
        _spk = self._extras.get("spikes")
        if _spk:
            _rates = self._extras.get("rates") or {}
            _sizes = self._extras.get("sizes") or {}
            _pops = list(_spk)
            # Key the population axis by the same filename-safe token the per-population raster variables use (``spikes__<key>__t/i``), so a consumer can select a rate by name and map it straight to that population's raster — never a positional zip against attrs.
            _pops_key = [_san(p) for p in _pops]
            for pop, key in zip(_pops, _pops_key, strict=True):
                t = np.asarray(_spk[pop].get("t_ms"), dtype=float)
                idx = np.asarray(_spk[pop].get("i"), dtype=float)
                dim = f"spike__{key}"
                data_vars[f"spikes__{key}__t"] = xr.DataArray(t, dims=[dim])
                data_vars[f"spikes__{key}__i"] = xr.DataArray(idx, dims=[dim])
            if _rates:
                data_vars["population__firing_rate"] = xr.DataArray(
                    np.asarray([_rates.get(p, np.nan) for p in _pops], dtype=float),
                    dims=["population"],
                    coords={"population": _pops_key},
                )
            if _sizes:
                data_vars["population__size"] = xr.DataArray(
                    np.asarray([_sizes.get(p, 0) for p in _pops], dtype=float),
                    dims=["population"],
                    coords={"population": _pops_key},
                )
            self._extras.setdefault("_spike_pops", _pops)

        # Recorded synapse-internal state (u, x): the continuous population-mean trace measured by the backend's observation probe, one time series per recorded variable, on its own (coarser) time axis. Keyed by the filename-safe source-population name.
        _syn = self._extras.get("synapse_state")
        if _syn:
            for key, d in _syn.items():
                sk = _san(key)
                dim = f"syntime__{sk}"
                tvals = np.asarray(d["t_ms"], dtype=float)
                for var, arr in d["vars"].items():
                    data_vars[f"synapse__{sk}__{var}"] = xr.DataArray(
                        np.asarray(arr, dtype=float), dims=[dim], coords={dim: tvals}
                    )

        # The trajectory, `integration__trajectory` beside the stimulus signals on its clock, is kept wherever every output is saved (`record_only` off), where the integration declares `record: true`, and, left unset, by a run that writes nothing else (no sweep, observation, continuation or fit), so `tvbo run` reproduces a raw forward run, such as a NeuroML EPSP train, as a native container.
        record = getattr(getattr(self.source, "integration", None), "record", None)
        _idata = getattr(self.integration, "data", None)
        if hasattr(_idata, "dims") and (not record_only or (record if record is not None else not data_vars)):
            data_vars["integration__trajectory"] = _idata
            if "time" in _idata.coords:
                data_vars.update(stimulus_signals(self.source, _idata.coords["time"].values))
        # A timed run (`execution.timing`) carries its record in ``_extras["timing"]``, labelled by `tvbo.run.timing.RunTiming.record`; it joins after the trajectory above, so a timed forward run keeps its trajectory unless its integration declares `record: false`.
        data_vars.update({f"timing__{field}": da for field, da in (self._extras.get("timing") or {}).items()})
        if record is False and not data_vars:
            raise ValueError(
                f"the run of experiment {getattr(self.source, 'label', None) or getattr(self.source, 'id', None)!r} holds nothing to write: its integration declares `record: false` and the run recorded no observation, exploration, fit, spike or timing record. Drop `record: false`, or declare what the run keeps."
            )

        stem = "result"
        if self.source is not None and hasattr(self.source, "get_result_stem"):
            try:
                stem = self.source.get_result_stem()  # BIDS pybids-generated, filename-safe
            except Exception:
                stem = "result"

        # A shard's provenance sidecar is written once by the gather pass, not per task.
        is_shard = any(_is_partial_shard(e) for e in (self.explorations or {}).values())

        # A sweep's or ensemble's copy of an observation is sampled on the base run's clock, so it takes the base copy's `time` stamps wherever the two have as many samples.
        for _vn, _da in list(data_vars.items()):
            _base = next((data_vars[_k] for _k in (f"integration__{_vn}", f"observation__{_vn}") if _k in data_vars), None)
            if (
                _base is not None
                and "time" in _da.dims
                and "time" not in _da.coords
                and "time" in _base.coords
                and _base.sizes["time"] == _da.sizes["time"]
            ):
                data_vars.relabel(_vn, _da.assign_coords(time=_base.coords["time"].values))

        # Several explorations in one experiment each write a `<expl>__results` variable; their sweep dims can share a name (`point`, `K[0]`, …) at different sizes, which `xr.Dataset` rejects. Rename the colliding dim per-variable so they coexist. Fires only on a real conflict, so single-exploration/single-sweep experiments are untouched.
        if len(data_vars) > 1:
            from collections import defaultdict

            _dim_sizes: dict = defaultdict(set)
            _first_stamps: dict = {}
            _conflicting = set()
            for _da in data_vars.values():
                for _d, _s in zip(_da.dims, _da.shape, strict=True):
                    _dim_sizes[_d].add(int(_s))
                    if _d in _da.coords:
                        _stamps = pd.Index(_da.coords[_d].values)
                        if not _first_stamps.setdefault(_d, _stamps).equals(_stamps):
                            _conflicting.add(_d)
            # Two axes of one name collide when their lengths differ or their coordinates do: `xr.Dataset` would outer-join the second kind and pad both variables with NaN.
            _conflicting |= {_d for _d, _sizes in _dim_sizes.items() if len(_sizes) > 1}
            if _conflicting:
                data_vars = {
                    _vn: (
                        _da.rename({_d: f"{_vn}__{_d}" for _d in _da.dims if _d in _conflicting})
                        if any(_d in _conflicting for _d in _da.dims)
                        else _da
                    )
                    for _vn, _da in data_vars.items()
                }

        written = []
        if data_vars:
            _attrs = {"tvbo_class": "tvbo:ExperimentResult", "sidecar_file": f"{stem}.yaml"}
            if is_shard:
                _attrs["is_shard"] = 1  # what places it among the parts a gather concatenates, whatever its file is named
            if self._extras.get("spikes"):
                # The same filename-safe token used for the raster variables and the population coord, so attrs, coord and variable names all agree (no raw-vs-sanitised drift).
                _attrs["populations"] = [_san(p) for p in self._extras["spikes"]]
                for _k in ("duration_ms", "dt_ms", "transient_ms"):
                    if self._extras.get(_k) is not None:
                        _attrs[_k] = float(self._extras[_k])
                # Stated rather than inferred: a raster is on the measurement clock, so its settle carries negative timestamps and t = 0 opens the measured window. A file written before this attribute existed counts from the start of integration instead, and the absence of the attribute is what says so.
                _attrs["spike_time_origin"] = "measurement"
            if self._extras.get("synapse_state"):
                _attrs["synapse_recorded"] = [_san(k) for k in self._extras["synapse_state"]]
            placeholders = [
                f"{name} {da.dims}" for name, da in data_vars.items() if any(_PLACEHOLDER_AXIS.search(str(d)) for d in da.dims)
            ]
            if placeholders:
                logger.warning(
                    "the result container stores %d variable(s) on placeholder axes, `<name>_d<i>`, which no declaration names: %s. Declare `dims:` on the observation, or `output_dims` on the function its pipeline calls.",
                    len(placeholders),
                    "; ".join(placeholders),
                )
            ds = xr.Dataset(data_vars, attrs=_attrs)
            # A run pinned on sweep axes is one point of them, and says which by a scalar coordinate per scalar pin, leaving its dimensions as an unpinned run's.
            pins = {p: v for p, v in (getattr(self.source, "_pinned_axes", None) or {}).items() if np.ndim(v) == 0}
            if clash := sorted(set(pins) & {str(name) for name in ds.data_vars}):
                raise ValueError(
                    f"the run is pinned on the axis {clash[0]!r}, which its result container records as a coordinate of that name, and it also writes the variable {clash[0]!r}, which that coordinate would replace; give the observation another name, or spell the axis by another path to its slot."
                )
            ds = ds.assign_coords(pins)
            # A counting axis with no coordinate is written by h5netcdf as a zero-filled placeholder scale, so a reader that opens the file finds the axis named and its index gone. Numbering it here by position makes an optimizer's step, an algorithm's iteration and a staged selection's stage selectable by name where the result did not hold the numbers themselves, as the continuation branch's own `step` already is.
            ds = ds.assign_coords(
                {
                    dim: np.arange(size)
                    for dim, size in ds.sizes.items()
                    if dim not in ds.coords and dim.rsplit("__", 1)[-1] in ("step", "iteration", "stage")
                }
            )
            h5 = os.path.join(out_dir, f"{stem}.h5")
            write_container(ds, h5, compress, experiment_units(self.source))
            written.append(h5)

        if not is_shard and written and self.source is not None and hasattr(self.source, "freeze_yaml"):
            written += self._write_provenance(out_dir, stem, results=written)
        return written

    def _write_provenance(self, out_dir, stem, results) -> list:
        """Write the re-run recipe and the BIDS sidecars, reporting whatever failed.

        The results are on disk by the time this runs, so one metadata step failing must not skip the others — and must not pass unremarked either, which is how a result set that lost its recipe came to look like a complete one. Every step is attempted and the failures are raised together, naming the results that were written.
        """

        def _recipe():
            """The spec plus its frozen connectome companion, reproducible on reload with no data sources present."""
            network_stem = (
                self.source.get_network_stem()
                if hasattr(self.source, "get_network_stem")
                else f"{stem.rsplit('_', 1)[0]}_network"
            )
            yaml_text = self.source.freeze_yaml(out_dir, network_stem=network_stem)
            yaml_path = os.path.join(out_dir, f"{stem}.yaml")
            with open(yaml_path, "w", encoding="utf-8") as fh:
                fh.write(yaml_text)
            return [yaml_path]

        written, failures = [], []
        for label, write in (
            ("re-run recipe", _recipe),
            ("BIDS dataset_description", lambda: write_dataset_description(out_dir, self.source)),
        ):
            try:
                written += write()
            except Exception as exc:
                failures.append(f"  {label}: {type(exc).__name__}: {exc}")
        if failures:
            raise RuntimeError(
                "the results were written but their provenance was not:\n"
                + "\n".join(failures)
                + "\nresults on disk:\n"
                + "\n".join(f"  {path}" for path in results + written)
            )
        return written

    def plot(self, **kwargs):
        """Dispatch plot to the most relevant sub-result."""
        if self.integration is not None:
            return self.integration.plot(**kwargs)
        if self.continuations:
            cont = next(iter(self.continuations.values()))
            if hasattr(cont, "plot"):
                return cont.plot(**kwargs)
        if self.explorations:
            expl = next(iter(self.explorations.values()))
            if hasattr(expl, "plot"):
                return expl.plot(**kwargs)
        raise AttributeError("No plottable sub-result found")

    def __repr__(self):
        label = self.name or "Experiment"
        lines = [label]

        sections = []
        if self.integration is not None:
            sections.append(("integration", self.integration))
        if self.algorithms:
            sections.append(("algorithms", self.algorithms))
        if self.optimizations:
            sections.append(("optimizations", self.optimizations))
        if self.explorations:
            sections.append(("explorations", self.explorations))
        if self.continuations:
            sections.append(("continuations", self.continuations))

        for i, (section, val) in enumerate(sections):
            is_last_section = i == len(sections) - 1
            sec_conn = "└── " if is_last_section else "├── "
            sec_ext = "    " if is_last_section else "│   "

            lines.append(f"{sec_conn}{section}")

            if isinstance(val, (SimulationResult, AlgorithmResult, OptimizationResult, ExplorationResult)):
                detail_lines = self._format_details(val, sec_ext + "    ")
                lines.extend(detail_lines)
            elif hasattr(val, "keys"):
                child_keys = [k for k in val.keys() if not str(k).startswith("_")]
                for j, child_key in enumerate(child_keys):
                    is_last_child = j == len(child_keys) - 1
                    child_conn = "└── " if is_last_child else "├── "
                    child_ext = "    " if is_last_child else "│   "
                    child_val = val[child_key]
                    lines.append(f"{sec_ext}{child_conn}{child_key}")
                    detail_lines = self._format_details(child_val, sec_ext + child_ext)
                    lines.extend(detail_lines)

        return "\n".join(lines)

    def _format_details(self, val, prefix):
        """Format details of a result object."""
        details = []

        if isinstance(val, SimulationResult):
            shape = tuple(val.data.shape) if val.data is not None else None
            if shape:
                details.append(f"{prefix}data: {shape}")
            if val.observations:
                obs_keys = list(val.observations.keys())
                details.append(f"{prefix}observations: {obs_keys}")

        elif isinstance(val, AlgorithmResult):
            details.append(f"{prefix}n_iterations: {val.n_iterations}")
            if val.history:
                hist_keys = [k for k in val.history.keys() if not str(k).startswith("_")]
                details.append(f"{prefix}history: {hist_keys}")

        elif isinstance(val, OptimizationResult):
            details.append(f"{prefix}n_steps: {val.n_steps}")
            if val.final_loss is not None:
                details.append(f"{prefix}final_loss: {val.final_loss:.4f}")
            if val.history:
                hist_keys = [k for k in val.history.keys() if not str(k).startswith("_")]
                details.append(f"{prefix}history: {hist_keys}")
            if val.simulation and val.simulation.observations:
                obs_keys = list(val.simulation.observations.keys())
                details.append(f"{prefix}simulation.observations: {obs_keys}")

        elif isinstance(val, ExplorationResult):
            if val.axes:
                axis_names = [(ax.get("name", ax.name) if hasattr(ax, "get") else getattr(ax, "name", "?")) for ax in val.axes]
                details.append(f"{prefix}axes: {axis_names}")
            if val.shape:
                details.append(f"{prefix}shape: {val.shape}")
            if val.observable:
                details.append(f"{prefix}observable: {val.observable}")

        return details

    def _repr_markdown_(self):
        """Rich display for Jupyter notebooks."""
        return f"```\n{self.__repr__()}\n```"

    # ── Export ─────────────────────────────────────

    def export(self, output_dir, subject="01", session=None, description="tvbsim"):
        """Export results and metadata to a BIDS-compatible directory.

        Writes experiment specification as YAML and simulation data as netCDF/HDF5, following BEP034 directory conventions::

            output_dir/
            ├── dataset_description.json
            ├── sub-{subject}/
            │   ├── sub-{subject}_desc-{desc}_experiment.yaml
            │   └── ts/
            │       ├── sub-{subject}_desc-{desc}_ts-sim_State.nc
            │       ├── sub-{subject}_desc-{desc}_ts-sim_State.json
            │       └── sub-{subject}_desc-{desc}_ts-{obs}_BOLD.nc  (per observation)

        Parameters
        ----------
        output_dir : str or Path
            Root output directory (created if it doesn't exist).
        subject : str
            BIDS subject label (default ``"01"``).
        session : str or None
            BIDS session label (optional).
        description : str
            BIDS ``desc-`` entity (default ``"tvbsim"``).

        Returns:
        -------
        pathlib.Path
            Path to the output directory.
        """
        from pathlib import Path

        output_dir = Path(output_dir)
        sub = f"sub-{subject}"
        ses = f"ses-{session}" if session else None
        desc = f"desc-{description}" if description else ""

        sub_dir = output_dir / sub
        if ses:
            sub_dir = sub_dir / ses
        sub_dir.mkdir(parents=True, exist_ok=True)

        prefix = f"{sub}_{desc}" if desc else sub

        # ── 1. Dataset description ────────────────────
        dd_path = output_dir / "dataset_description.json"
        if not dd_path.exists():
            dd = {
                "Name": self.name or "TVBO Simulation Experiment",
                "BIDSVersion": "1.9.0",
                "DatasetType": "derivative",
                "GeneratedBy": [{"Name": "tvbo", "Description": "The Virtual Brain Ontology"}],
            }
            dd_path.write_text(json.dumps(dd, indent=2))

        # ── 2. Experiment specification YAML ──────────
        if self.source is not None:
            yaml_path = sub_dir / f"{prefix}_experiment.yaml"
            self.source.to_yaml(str(yaml_path))

        # ── 3. Integration data ───────────────────────
        if self.integration is not None and self.integration.data is not None:
            ts_dir = sub_dir / "ts"
            ts_dir.mkdir(exist_ok=True)
            ts_prefix = f"{prefix}_ts-sim"

            self._write_data(
                self.integration.data,
                ts_dir / f"{ts_prefix}_State",
            )

            # Sidecar
            sidecar = self._build_sidecar(self.integration)
            (ts_dir / f"{ts_prefix}_State.json").write_text(json.dumps(sidecar, indent=2, default=str))

            # Observations
            for obs_name, obs in self.integration.observations.items():
                obs_path = ts_dir / f"{prefix}_ts-{obs_name}"
                if isinstance(obs, xr.DataArray):
                    self._write_data(obs, obs_path)
                elif hasattr(obs, "data"):
                    self._write_data(trajectory(obs.data, getattr(obs, "time", None)), obs_path)

            # Transient
            if self.integration.transient is not None and self.integration.transient.data is not None:
                self._write_data(
                    self.integration.transient.data,
                    ts_dir / f"{prefix}_ts-transient_State",
                )

        # ── 4. Algorithm results ──────────────────────
        for algo_name, algo in self.algorithms.items():
            algo_dir = sub_dir / "ts"
            algo_dir.mkdir(exist_ok=True)
            if isinstance(algo, AlgorithmResult) and algo.post_tuning is not None:
                if algo.post_tuning.data is not None:
                    self._write_data(
                        algo.post_tuning.data,
                        algo_dir / f"{prefix}_ts-{algo_name}_State",
                    )

        # ── 5. Optimization results ───────────────────
        for opt_name, opt in self.optimizations.items():
            opt_dir = sub_dir / "ts"
            opt_dir.mkdir(exist_ok=True)
            if isinstance(opt, OptimizationResult) and opt.simulation is not None:
                if opt.simulation.data is not None:
                    self._write_data(
                        opt.simulation.data,
                        opt_dir / f"{prefix}_ts-{opt_name}_State",
                    )

        return output_dir

    @staticmethod
    def _write_data(da, path_stem):
        """Write an xr.DataArray to netCDF (preferred) or HDF5.

        Tries engines in order: h5netcdf → scipy (netCDF3).
        The file extension is set automatically (.nc).
        """
        path_stem = Path(path_stem)
        ds = da.to_dataset(name="data")
        nc_path = path_stem.with_suffix(".nc")
        for engine in ("h5netcdf", "scipy"):
            try:
                ds.to_netcdf(nc_path, engine=engine)
                return nc_path
            except ImportError:
                continue
        raise ImportError("netCDF export requires scipy or h5netcdf. Install with: pip install h5netcdf")

    @staticmethod
    def _build_sidecar(sim_result):
        """Build a JSON sidecar dict for a SimulationResult."""
        sidecar = {}
        if sim_result.data is not None:
            sidecar["Shape"] = list(sim_result.data.shape)
            sidecar["Dimensions"] = list(sim_result.data.dims)
            if "variable" in sim_result.data.coords:
                sidecar["StateVariables"] = list(sim_result.data.coords["variable"].values)
            if "node" in sim_result.data.coords:
                sidecar["Regions"] = list(sim_result.data.coords["node"].values)
            if sim_result.time is not None and len(sim_result.time) > 1:
                dt = float(sim_result.time[1] - sim_result.time[0])
                sidecar["SamplingPeriod"] = dt
                sidecar["SamplingPeriodUnit"] = "ms"
        if sim_result.observations:
            sidecar["Observations"] = list(sim_result.observations.keys())
        return sidecar

    # ── Class methods ─────────────────────────────

    @classmethod
    def from_tvb(cls, simulator, result=None, transient_time=0.0, start_step=None):
        """The result of a run of a TVB *simulator*, tvbo's or any other, as a run on the ``tvb`` backend reports it (`tvbo.run.results.tvb.tvb_recording`).

        Parameters
        ----------
        simulator : tvb.simulator.simulator.Simulator
            A configured TVB simulator.
        result : list of (time_array, data_array) tuples, optional
            Output of ``simulator.run()``. If *None*, the simulator is run using its ``simulation_length``.
        transient_time : float
            Length of the leading settle inside the run, in the simulator's time unit. TVB integrates it as part of one simulation; it is marked here so the result cuts it at t=0 exactly as every other backend does.
        start_step : int, optional
            The simulator's ``current_step`` before the run that produced *result*. TVB stamps the sample of step k at ``k * dt``, and a configure on an initial history of H rows has already counted H - 1 steps, so the run opens at ``start_step * dt``. Read from the simulator when *result* is *None*; required with *result*.

        Returns:
        -------
        ExperimentResult
        """
        if result is None:
            start_step = simulator.current_step
            result = simulator.run()
        elif start_step is None:
            raise ValueError(
                "ExperimentResult.from_tvb needs `start_step`, the simulator's `current_step` before the run that produced `result`: TVB stamps each sample by its step count, which an initial history advances before the first step, so the result's own time axis does not say where the run opened."
            )
        from tvbo.run.results.build import experiment_result
        from tvbo.run.results.tvb import tvb_recording

        return experiment_result(tvb_recording(simulator, result, float(transient_time), start_step))
