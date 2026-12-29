"""Lays everything one run produced into a single labelled dataset, the result container.

Each kind of output has a prefix of its own (``integration__``, ``observation__``, ``optimization__<name>__``, ``algorithm__<name>__``, ``estimate__``, ``inference__<name>__``, ``continuation__<name>__``, ``spikes__``, ``synapse__``, ``timing__``), and an observation of a sweep keeps its own name, so a reader selects by name and never by position.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from functools import cached_property

import numpy as np
import pandas as pd
import xarray as xr

from tvbo.generate.printing.expressions import declared_observation_coords
from tvbo.run.results.continuation import continuation_variables
from tvbo.run.results.grid import is_partial_shard
from tvbo.run.results.labels import PLACEHOLDER_AXIS, fitting_labels, node_array_dims
from tvbo.run.results.observations import known_observation_dims, recorded_observation_names, unwrap_observation
from tvbo.run.results.optimization import OptimizationResult, jax_array
from tvbo.run.results.spiking import spiking_attributes, spiking_variables
from tvbo.run.results.stimuli import stimulus_signals
from tvbo.run.results.tuning import algo_tuned_params, last_window_attrs
from tvbo.specify.elaboration.outputs import container_name, placeholder_dims
from tvbo.specify.elaboration.shapes import NODE_AXES

logger = logging.getLogger(__name__)

COUNTING_AXES = ("step", "iteration", "stage")
"""The axes that count: an optimizer's steps, an algorithm's iterations and the stages of a staged selection. Each is numbered by position where the result does not hold the numbers."""


class ContainerVariables(dict):
    """The variables of one result container by name, each written once: a second write to a name it already holds is two outputs claiming one name, refused by that name, where a plain dict would keep the later and drop the earlier without a word. :meth:`relabel` replaces a variable by the same output with new labels."""

    def __setitem__(self, name, value):
        if name in self:
            raise ValueError(
                f"two outputs of this run are written to the result container under one name, {name!r}; the second would replace the first. Rename one of the outputs the experiment declares."
            )
        super().__setitem__(name, value)

    def update(self, other=(), /, **named):
        """Add every variable of *other* and *named*, each under a name not yet taken."""
        for name, value in dict(other, **named).items():
            self[name] = value

    def relabel(self, name, value):
        """Replace the variable *name* by *value*, the same output with new labels."""
        if name not in self:
            raise KeyError(name)
        super().__setitem__(name, value)


SHARE = ("shard_index", "shard_count", "sweep_cells")
"""The attributes that say which share of its sweep a shard's container holds (:attr:`tvbo.run.results.experiment.ExperimentResult.share`)."""


class ResultContainer:
    """The dataset one :class:`~tvbo.run.results.experiment.ExperimentResult` is saved as.

    Args:
        result: The result of the run.
        record_only: Whether to leave out what the recipe says not to store: observations that only feed another one, and a trajectory beside other outputs.
    """

    def __init__(self, result, record_only: bool = True):
        self._result = result
        self._source = result.source
        self._record_only = record_only
        self.variables = ContainerVariables()

    def dataset(self) -> xr.Dataset | None:
        """Every output of the run as one dataset, or ``None`` where the run kept nothing; a run whose recipe says to store nothing at all is refused."""
        for collect in (
            self._explorations,
            self._integration_observations,
            self._observations,
            self._optimizations,
            self._inferences,
            self._algorithms,
            self._estimates,
        ):
            collect()
        for name, continuation in (self._result.continuations or {}).items():
            self.variables.update(continuation_variables(f"continuation__{container_name(name)}", continuation))
        self.variables.update(spiking_variables(self._result._extras))
        self._trajectory()
        self.variables.update({f"timing__{field}": da for field, da in (self._result._extras.get("timing") or {}).items()})
        if not self.variables:
            if self._records_trajectory is False:
                raise ValueError(
                    f"the run of experiment {getattr(self._source, 'label', None) or getattr(self._source, 'id', None)!r} holds nothing to write: its integration declares `record: false` and the run recorded no observation, exploration, fit, spike or timing record. Drop `record: false`, or declare what the run keeps."
                )
            return None
        self._stamp_sweeps()
        self._warn_of_placeholders()
        return self._numbered_and_pinned(xr.Dataset(_one_axis_per_name(self.variables), attrs=self._attributes()))

    @property
    def _records_trajectory(self) -> bool | None:
        """What the integration of the recipe declares under ``record``, ``None`` where it leaves it open."""
        return getattr(getattr(self._source, "integration", None), "record", None)

    @cached_property
    def _node_labels(self) -> list[str] | None:
        """The node labels of the network, ``bids:`` placeholders resolved. Resolving can read files, so an output without a node axis never asks for them."""
        resolved = getattr(self._source, "resolved_node_labels", None)
        labels = resolved() if callable(resolved) else None
        if labels is None or len(labels) == 0:
            labels = getattr(getattr(self._source, "network", None), "node_labels", None)
        return [str(label) for label in labels] if labels is not None and len(labels) else None

    def _node_count(self) -> int:
        """How many nodes the network labels, for a size-checked :func:`node_array_dims`."""
        return len(self._node_labels or ())

    @cached_property
    def _known_dims(self) -> dict:
        """The axis names of each observation whose axes are known."""
        return known_observation_dims(self._source)

    @cached_property
    def _declared_coords(self) -> dict:
        """The coordinates each observation declares."""
        return declared_observation_coords(self._source)

    def _observed(self, obs_name, da):
        """*da*, the array observation *obs_name* returned, with the coordinates the observation declares."""
        from tvbo.run.analysis.procedures import with_coordinates

        return with_coordinates(f"observation {str(obs_name)!r}", da, self._declared_coords.get(str(obs_name), {}))

    def _with_node_labels(self, da):
        """*da* with the node labels on whichever of its axes is a node axis (:func:`fitting_labels`)."""
        return da.assign_coords(fitting_labels([str(d) for d in da.dims], da.shape, nodes=self._node_labels))

    def _numeric(self, name, arr, dims=None):
        """*arr* as a float ``DataArray``, or None when it holds nothing numeric.

        ``dims`` are the caller's DECLARED axis names, used when the value carries none of its own: an unnamed axis is only selectable positionally, so a per-node fit result would otherwise arrive keyed on nothing.
        """
        if arr is None:
            return None
        try:
            arr = jax_array(arr)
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
        # An already-labelled value keeps its own dims and coords: observations are named at construction (`observation_dataarray`), and re-deriving names here, from shape alone, could only contradict them.
        if getattr(arr, "dims", None) and len(arr.dims) == a.ndim:
            return xr.DataArray(a, dims=[str(d) for d in arr.dims], coords=getattr(arr, "coords", None))
        if dims and len(dims) == a.ndim:
            dims = [str(d) for d in dims]
            # Labels are asked for only when one of the declared axes is a node axis, so an array with none never pays for resolving them.
            nodes = self._node_labels if any(d in NODE_AXES for d in dims) else None
            return xr.DataArray(a, dims=dims, coords=fitting_labels(dims, a.shape, nodes=nodes))
        # No declared axes: an honest placeholder. A length matching the node count is not evidence of a node axis — a four-sample trace in a four-node network has the same shape — and a guess that lands wrong paints a brain map with the wrong region's value while looking labelled.
        return xr.DataArray(a, dims=placeholder_dims(name, a.ndim))

    def _leaves(self, prefix, obj, dims=None):
        """Yield (var_name, DataArray) for the numeric leaves of a nested pytree.

        An underscore-prefixed key is the backend's own scaffolding rather than a result: a solver's parameter pytree carries its step size, its history indices and its stage bookkeeping beside the values it fitted, and writing those into the container states them as outcomes of the run. One of them is a subtree named ``time``, which no group in the result tree can be called, because the container's ``time`` coordinate is inherited by every group.
        """
        leaf = self._numeric(prefix.rsplit("__", 1)[-1], obj, dims=dims)
        if leaf is not None:
            yield prefix, leaf
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).startswith("_"):
                    continue
                yield from self._leaves(f"{prefix}__{container_name(k)}", v)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                yield from self._leaves(f"{prefix}__{i}", v)

    def _multistart(self, prefix, starts, parameter_dims):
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
            ("final", starts.get("final", {}), lanes, "__", self._known_dims),
            ("history", starts.get("history", {}), lanes + ("step",), ".", parameter_dims),
            ("start", starts.get("start", {}), ("start",), ".", parameter_dims),
        ):
            for path, values in by_path.items():
                named[f"{group}__{container_name(path).replace('.', separator)}"] = (
                    values,
                    _own_axes(container_name(path), values, lead, own.get(path)),
                )
        out = {}
        for field, (values, dims) in named.items():
            da = self._numeric(field, values, dims=dims)
            if da is not None:
                out[f"{prefix}__{field}"] = da
        return out

    def _fit_observations(self, observations, prefix_for, attrs=None):
        """Persist a fit's observations under ``prefix_for(name)``: what the evaluation achieved (simulated FC + reconciled empirical target) and, for a tuning algorithm, what its loop computed over the window the last iteration read.

        Saving these makes the fit OUTCOME legible from the artifact, not only the tuned parameters. Each keeps the axes it is declared or followed on, so a per-node result lands on a labelled `node` axis like the `estimate__` params beside it rather than an unnamed one. *attrs* is written on every variable of the call, for a group whose name does not say which point of the run it describes.
        """
        for obs_name, obs in (observations or {}).items():
            for var, da in self._leaves(
                prefix_for(obs_name), unwrap_observation(obs), dims=self._known_dims.get(str(obs_name))
            ):
                if var == prefix_for(obs_name):
                    da = self._observed(obs_name, da)
                    # A labelled array states its own times, and its `.time` counts samples where it has none.
                    stamps = None if isinstance(obs, xr.DataArray) else getattr(obs, "time", None)
                    if stamps is not None and "time" not in da.coords and np.shape(stamps) == (da.sizes.get("time"),):
                        da = da.assign_coords(time=np.asarray(stamps))
                self.variables[var] = da.assign_attrs(attrs) if attrs else da

    def _tracked_dims(self, shape, declared):
        """Axis names for one per-iteration record: the iteration it was taken at, then the axes of the value itself.

        The value's own axes come from the observation's declaration where it has one, and otherwise from the node axes a per-node vector or per-edge matrix implies — the same convention the ``estimate__`` parameters beside them use. None where neither answers, so the container falls back to positional names rather than naming an axis it cannot know.
        """
        rest = list(declared or ())
        if len(rest) == len(shape) - 1:
            return ("iteration", *rest)
        if len(shape) == 1:
            return ("iteration",)
        trailing = node_array_dims(shape[1:], self._node_count)
        return ("iteration", *trailing) if trailing else None

    def _explorations(self):
        """Every observation of every sweep under its own name, or as ``<exploration>__<name>`` where two sweeps hold one of that name, with the points of each array-valued axis and the grid of results."""
        by_output = ContainerVariables()
        for expl_name, expl in (self._result.explorations or {}).items():
            # ExplorationResult labels every observation as a DataArray at construction (grid and warm-start alike), so this stays uniform.
            for obs_name, da in (getattr(expl, "observations", None) or {}).items():
                if da is not None and hasattr(da, "dims"):
                    by_output[(container_name(expl_name), container_name(obs_name))] = self._observed(obs_name, da)
            # An array-valued axis's materialised points ride along as ``axis_points__<axis>``, aligned with the grid dim of the same name and labelled on their node axes. Written for every run, shards included — the gather pass recognises the reserved prefix and carries the sidecar past its point-concat — so the reassembled artifact is as self-describing as a local one.
            swept = [da for da in (getattr(expl, "observations", None) or {}).values() if hasattr(da, "dims")]
            if getattr(expl, "results", None) is not None:
                swept.append(expl.as_grid())
            flat = is_partial_shard(expl) or any("point" in da.dims for da in swept)
            for ax_label, da in (getattr(expl, "axis_points", None) or {}).items():
                if da is not None and hasattr(da, "dims"):
                    da = self._with_node_labels(da)
                    if flat:
                        # On flat points, a shard's or a paired sweep's, the axis name is a per-point COORDINATE, which a same-named dimension would silently displace. The reserved suffix keeps them apart; the gather pass renames it back where the axis becomes a real dimension.
                        da = da.rename({da.dims[0]: f"{da.dims[0]}__point"})
                    by_output[(container_name(expl_name), f"axis_points__{container_name(ax_label)}")] = da
            if getattr(expl, "results", None) is not None:
                by_output[(container_name(expl_name), "results")] = self._with_node_labels(expl.as_grid())
        outputs = [o for _, o in by_output]
        for (e, o), da in by_output.items():
            self.variables[o if outputs.count(o) == 1 else f"{e}__{o}"] = da

    def _integration_observations(self):
        """The observations of the base run, those the recipe says not to record left out."""
        # An analysis observation (a Fisher curve, a gradient) is a bare array with no dims, so it goes through self._numeric rather than being dropped by the labelled-only guard.
        integ_obs = getattr(self._result.integration, "observations", None) if self._result.integration is not None else None
        # An observation declared `record: false` is an intermediate the recipe says not to store, on the base run's copy as on the declared one.
        unrecorded = (
            {
                str(n)
                for n, o in (getattr(self._source, "observations", None) or {}).items()
                if getattr(o, "record", None) is False
            }
            if self._record_only
            else set()
        )
        if integ_obs and hasattr(integ_obs, "items"):
            for obs_name, obs in integ_obs.items():
                if str(obs_name) in unrecorded:
                    continue
                da = unwrap_observation(obs)
                if da is not None and not hasattr(da, "dims"):
                    da = self._numeric(f"integration__{container_name(obs_name)}", da)
                if da is not None and hasattr(da, "dims"):
                    self.variables[f"integration__{container_name(obs_name)}"] = da

    def _observations(self):
        """The recorded observations; one that returns a nested result is stored leaf by leaf."""
        observations = getattr(self._result, "observations", None) or {}
        kept = recorded_observation_names(self._result) if self._record_only else observations
        for obs_name, obs in observations.items():
            if obs_name not in kept:
                continue
            key = f"observation__{container_name(obs_name)}"
            # Flatten via self._leaves, not self._numeric: an observation may return a nested pytree (e.g. a per-hemisphere wave metric {lh:{...}, rh:{...}}), which self._numeric drops whole (np.asarray(dict) raises → None → silently unsaved). For an array value self._leaves yields the single leaf unchanged, so this is a superset — the same flattening already used for optimization fitted params.
            for var, da in self._leaves(key, unwrap_observation(obs)):
                self.variables[var] = self._observed(obs_name, da) if var == key else da

    def _optimizations(self):
        """What every fit found and the path it took."""
        for opt_name, opt in (self._result.optimizations or {}).items():
            opt_prefix = f"optimization__{container_name(opt_name)}"
            others = set(self.variables)
            # The loss trajectory and the wall-clock seconds are one value per saved optimization step, on a `step` axis a convergence panel selects on, as the algorithms' `iteration` history is beside them, labelled below with the step each was saved at; `stopped_at` is written only when a wall-time budget stopped the fit.
            for field, field_dims in (
                ("wall_time", ("step",)),
                ("stopped_at", None),
                ("final_loss", None),
                ("loss_trajectory", ("step",)),
            ):
                da = self._numeric(field, getattr(opt, field, None), dims=field_dims)
                if da is not None:
                    self.variables[f"{opt_prefix}__{field}"] = da
            starts = getattr(opt, "_extras", {}).get("starts")
            fitted = getattr(opt, "fitted_params", None)
            parameter_dims = getattr(opt, "_extras", {}).get("parameter_dims") or {}
            if starts is not None:
                self.variables.update(self._multistart(opt_prefix, starts, parameter_dims))
            elif fitted is not None:
                # What the fit fitted, each free parameter on its own axes; the rest of the state it hands back is the start it was given or the solver's scaffolding.
                flat = OptimizationResult._flatten_params(fitted)
                for path in (p for p in parameter_dims if p in flat):
                    da = self._numeric(
                        container_name(path),
                        flat[path],
                        dims=_own_axes(container_name(path), flat[path], (), parameter_dims[path]),
                    )
                    if da is not None:
                        self.variables[f"{opt_prefix}__fitted__{container_name(path).replace('.', '__')}"] = da
            # The path the fit walked, stacked per parameter so the artifact carries the trajectory and not only its endpoint, on the same `step` axis the loss trajectory uses so a panel can draw loss and parameters against each other. It shares `_get_param_trajectories` with the parameter plot — a second walk would name different parameters for one fit, since the state a fit hands back is an object pytree that only that walk descends — and skips the solver's `_`-prefixed bookkeeping, which is scaffolding rather than a fitted result.
            trajectories = getattr(opt, "_get_param_trajectories", None)
            for traj_name, traj_arr in (trajectories() if callable(trajectories) else {}).items():
                if any(seg.startswith("_") for seg in str(traj_name).split(".")):
                    continue
                traj_da = self._numeric(
                    container_name(traj_name),
                    traj_arr,
                    dims=_own_axes(container_name(traj_name), traj_arr, ("step",), parameter_dims.get(traj_name)),
                )
                if traj_da is not None:
                    self.variables[f"{opt_prefix}__history__{container_name(traj_name)}"] = traj_da
            for obs_name, stacked in (getattr(opt, "trajectory_observations", None) or {}).items():
                followed = self._numeric(
                    container_name(obs_name), stacked, dims=("step",) + tuple(self._known_dims.get(str(obs_name)) or ())
                )
                if followed is not None:
                    self.variables[f"{opt_prefix}__trajectory__{container_name(obs_name)}"] = self._observed(
                        obs_name, followed
                    )
            for key in set(self.variables) - others:
                self.variables.relabel(key, _numbered(self.variables[key], "step", getattr(opt, "steps", None)))
            # The `__observation__` infix keeps these clear of the sibling `optimization__<name>__final_loss` / `__fitted__*` keys, which share the prefix.
            simulation = getattr(opt, "simulation", None)
            self._fit_observations(
                getattr(simulation, "observations", None),
                lambda n, prefix=opt_prefix: f"{prefix}__observation__{container_name(n)}",
            )

    def _inferences(self):
        """The posterior and the diagnostics of every parameter, with the weight and the distance of each draw and what a sampler recorded per generation; the variables of one inference share its axes, so a draw stays beside its weight, and inferences whose axes differ in length keep an axis of their own each."""
        draw_dims = {1: ("draw",), 2: ("chain", "draw")}
        of_inference: dict[str, dict] = {}
        for inf_name, inf in (self._result.inferences or {}).items():
            prefix = f"inference__{container_name(inf_name)}__"
            arrays = of_inference.setdefault(prefix, {})
            for param, samples in (getattr(inf, "posterior", None) or {}).items():
                da = self._numeric(container_name(param), samples, dims=draw_dims.get(np.ndim(samples)))
                if da is not None:
                    arrays[f"posterior__{container_name(param)}"] = da
            for quantity in ("weights", "distance"):
                if (values := getattr(inf, quantity, None)) is not None:
                    arrays[quantity] = self._numeric(quantity, values, dims=("draw",))
            for quantity, values in (getattr(inf, "history", None) or {}).items():
                arrays[f"history__{container_name(quantity)}"] = self._numeric(
                    container_name(quantity), values, dims=("generation",)
                )
            for param, stats in (getattr(inf, "diagnostics", None) or {}).items():
                if not hasattr(stats, "items"):
                    continue
                for stat, value in stats.items():
                    da = self._numeric(container_name(stat), value)
                    if da is not None:
                        self.variables[f"{prefix}diagnostics__{container_name(param)}__{container_name(stat)}"] = da
        lengths = {(dim, size) for arrays in of_inference.values() for da in arrays.values() for dim, size in da.sizes.items()}
        contested = [dim for dim in ("chain", "draw", "generation") if sum(name == dim for name, _ in lengths) > 1]
        for prefix, arrays in of_inference.items():
            for quantity, da in arrays.items():
                self.variables[prefix + quantity] = da.rename({dim: prefix + dim for dim in contested if dim in da.dims})

    def _algorithms(self):
        """What every tuning algorithm achieved, tracked over its iterations and read in its last window."""
        for algo_name, algo in (self._result.algorithms or {}).items():
            post = getattr(algo, "post_tuning", None)
            self._fit_observations(
                getattr(post, "observations", None) if post is not None else None,
                lambda n, _a=algo_name: f"algorithm__{container_name(_a)}__{container_name(n)}",
            )
            # An algorithm's `observations:` are what the recipe asks it to TRACK, so the container holds them per iteration and not only at the end: the tuned parameters its update rules write are recorded the same way and land beside them, which is what makes a fit's trajectory legible from the artifact rather than just its endpoint. The `history` segment is what puts them at `/algorithms/<name>/history/<track>` in the tree, one level below the post-tuning outputs they converge to.
            history = getattr(algo, "history", None)
            for track, value in history.items() if hasattr(history, "items") else ():
                key = f"algorithm__{container_name(algo_name)}__history__{container_name(track)}"
                shape = getattr(value, "shape", None)
                if not shape:
                    continue
                da = self._numeric(key, value, dims=self._tracked_dims(shape, self._known_dims.get(str(track))))
                if da is not None:
                    self.variables[key] = _numbered(da, "iteration", getattr(algo, "_extras", {}).get("iterations"))
            # The loop's windowed observations, whole, as the last iteration read them.
            self._fit_observations(
                getattr(algo, "_extras", {}).get("last_window"),
                lambda n, _a=algo_name: f"algorithm__{container_name(_a)}__last_window__{container_name(n)}",
                attrs=last_window_attrs(container_name(algo_name), algo),
            )
            for key, da in list(self.variables.items()):
                own = key.startswith(f"algorithm__{container_name(algo_name)}__last_window__")
                if own and "time" in da.dims and "time" not in da.coords:
                    # Its samples were taken while the parameters moved, and one Dataset would lend them the evaluation's times.
                    self.variables.relabel(key, da.rename(time=f"{key}__time"))
            # A best-iterate selection (Algorithm.selection) records which iteration the tuned state came from and the criterion value that chose it, a scalar for the run or one per stage under scope: stage; `stopped_at` is the iteration a wall-time budget (Algorithm.wall_time_budget) stopped the loop at, a scalar written only when it did.
            for field in ("selected_iteration", "selected_value", "stopped_at"):
                da = self._numeric(field, getattr(algo, "_extras", {}).get(field), dims=("stage",))
                if da is not None:
                    self.variables[f"algorithm__{container_name(algo_name)}__{field}"] = da

    def _estimates(self):
        """Each parameter an algorithm tunes as ``estimate__<parameter>`` on labelled node axes, so a warm start of another experiment reads it by label."""
        tuned_by = algo_tuned_params(self._source) if self._result.algorithms else {}
        if any(tuned_by.values()):  # nothing tuned → skip the flatten entirely
            estimates = {}
            for algo_name, algo in self._result.algorithms.items():
                fits = tuned_by.get(algo_name, set())
                for dotted, arr in OptimizationResult._flatten_params(getattr(algo, "state", None)).items():
                    param = dotted.rsplit(".", 1)[-1]
                    key = f"estimate__{container_name(param)}"
                    if param not in fits:
                        continue
                    a = np.asarray(getattr(arr, "values", arr))
                    if a.dtype == object or a.size == 0:
                        continue
                    # Label per-node vectors / per-edge matrices so the consumer reconciles by label with `.sel`; anything else (scalar) stays unlabelled.
                    da = self._numeric(key, a, dims=node_array_dims(a.shape, self._node_count))
                    if da is not None:
                        estimates[key] = da
            # Keyed by the parameter's last name segment, so a later fitting pass, or another group's parameter of that name, replaces an earlier one.
            self.variables.update(estimates)

    def _trajectory(self):
        """The trajectory and the stimulus signals on its clock: wherever every output is saved, where the integration declares ``record: true``, and, left unset, for a run that keeps nothing else."""
        record = getattr(getattr(self._source, "integration", None), "record", None)
        data = getattr(self._result.integration, "data", None)
        if hasattr(data, "dims") and (not self._record_only or (record if record is not None else not self.variables)):
            self.variables["integration__trajectory"] = data
            if "time" in data.coords:
                self.variables.update(stimulus_signals(self._source, data.coords["time"].values))

    def _stamp_sweeps(self):
        """Give a sweep's or ensemble's copy of an observation, sampled on the clock of the base run or of the evaluation after tuning, the ``time`` stamps of that copy where the two have as many samples."""
        tuned = (f"algorithm__{container_name(algorithm)}__" for algorithm in self._result.algorithms or {})
        bases = ("integration__", "observation__", *tuned)
        for name, da in list(self.variables.items()):
            if "time" not in da.dims or "time" in da.coords:
                continue
            base = next((self.variables[prefix + name] for prefix in bases if prefix + name in self.variables), None)
            if base is not None and "time" in base.coords and base.sizes["time"] == da.sizes["time"]:
                self.variables.relabel(name, da.assign_coords(time=base.coords["time"].values))

    def _attributes(self) -> dict:
        """The attributes of the container: its class, whether it is one part of a sweep and which (:data:`SHARE`), and what a spiking run states of its raster."""
        attrs = {"tvbo_class": "tvbo:ExperimentResult"}
        if self._result.is_shard:
            attrs["is_shard"] = 1
            attrs |= zip(SHARE, self._result.share or (), strict=False)
        return attrs | spiking_attributes(self._result._extras)

    def _warn_of_placeholders(self):
        """Name every variable stored on an axis no declaration names."""
        placeholders = [
            f"{name} {da.dims}" for name, da in self.variables.items() if any(PLACEHOLDER_AXIS.search(str(d)) for d in da.dims)
        ]
        if placeholders:
            logger.warning(
                "the result container stores %d variable(s) on placeholder axes, `<name>_d<i>`, which no declaration names: %s. Declare `dims:` on the observation, or `output_dims` on the function its pipeline calls.",
                len(placeholders),
                "; ".join(placeholders),
            )

    def _numbered_and_pinned(self, ds: xr.Dataset) -> xr.Dataset:
        """*ds* with a scalar coordinate for each sweep axis the run was pinned on, and its counting axes numbered: an axis without a coordinate is written as a zero-filled scale, so a reader would find it named and its index gone."""
        pins = {p: v for p, v in (getattr(self._source, "_pinned_axes", None) or {}).items() if np.ndim(v) == 0}
        if clash := sorted(set(pins) & {str(name) for name in ds.data_vars}):
            raise ValueError(
                f"the run is pinned on the axis {clash[0]!r}, which its result container records as a coordinate of that name, and it also writes the variable {clash[0]!r}, which that coordinate would replace; give the observation another name, or spell the axis by another path to its slot."
            )
        ds = ds.assign_coords(pins)
        return ds.assign_coords(
            {
                dim: np.arange(size)
                for dim, size in ds.sizes.items()
                if dim not in ds.coords and dim.rsplit("__", 1)[-1] in COUNTING_AXES
            }
        )


def _one_clock(a, b) -> bool:
    """Whether the ``time`` stamps *a* and *b* are the same but for the rounding of the arithmetic that produced them, two units in the last place of the largest at the coarser of their two precisions."""
    if len(a) != len(b) or not a.dtype.kind == b.dtype.kind == "f":
        return False
    largest = max(np.abs(a).max(), np.abs(b).max())
    return bool(np.abs(a - b).max() <= 2 * max(np.finfo(a.dtype).eps, np.finfo(b.dtype).eps) * largest)


def _one_axis_per_name(variables: dict) -> dict:
    """*variables* with every axis that means two things renamed to ``<variable>__<axis>``: two axes of one name differ where their lengths or their coordinates do, clocks by more than rounding, and a dataset would refuse the first kind and pad the second with NaN. Clocks that differ by rounding alone become the first of them."""
    variables, sizes, stamps, conflicting = dict(variables), defaultdict(set), {}, set()
    for name, da in list(variables.items()):
        for dim, size in da.sizes.items():
            sizes[dim].add(int(size))
            if dim in da.coords:
                index = pd.Index(da.coords[dim].values)
                first = stamps.setdefault(dim, index)
                if first.equals(index):
                    continue
                if dim == "time" and _one_clock(first, index):
                    variables[name] = da.assign_coords(time=first)
                else:
                    conflicting.add(dim)
    conflicting |= {dim for dim, lengths in sizes.items() if len(lengths) > 1}
    return {
        name: da.rename({dim: f"{name}__{dim}" for dim in da.dims if dim in conflicting}) for name, da in variables.items()
    }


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
