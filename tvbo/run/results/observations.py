"""What a run holds of one observation, and how the array it returned becomes a labelled one."""

import dataclasses
import json
import logging

import numpy as np
import xarray as xr

from tvbo.run.results.labels import fitting_labels
from tvbo.specify.pytree import Bunch

logger = logging.getLogger(__name__)


def unwrap_observation(obs):
    """An observation's array, whatever wrapper it arrived in.

    ``.data`` unwraps an ``ObservationResult``, but xarray spells its raw buffer the same way, so the same expression would strip the dims a labelled observation carries. Every site that reaches for an observation's array goes through here.
    """
    return obs if isinstance(obs, xr.DataArray) else getattr(obs, "data", obs)


def observation_dataarray(raw_data, dims=None, nodes=None, times=None, variables=None, name=None):
    """*raw_data* with its observation's DECLARED axes bound to its array, in whatever wrapper it arrived in.

    The axes are never inferred. An observation's output shape is fixed by the reduction that produced it or stated outright by the recipe's ``dims:``, so codegen emits the names (``_OBSERVATION_DIMS``, from ``utils.observation_dims``) and this only binds them, together with the network's node labels the caller already holds. Inferring from shape instead cannot tell an ``(n_freq, n_node)`` spectrum from an ``(n_node, n_node)`` matrix.

    An observation arrives wrapped — in an :class:`ObservationResult` carrying several named outputs, or in the solver's own solution object. Either way its ``.ys`` buffer is labelled in place, so binding the axes never costs the rest of what the wrapper carries, and the wrapper's own ``.ts`` is what stamps the time axis: a pipeline that subsampled reports the grid it actually sampled, which the integration's step grid no longer describes. An :class:`ObservationResult` that carries nothing beside its array, times and names is returned as that labelled array. A wrapper that refuses the assignment — a frozen solution object — keeps its unlabelled buffer rather than failing the run that produced it.

    Raises when a declaration contradicts the array it describes. Applying it would reshape the data and dropping it would leave the author's ``dims:`` silently ignored, which is the failure this declaration exists to end. A value with no axes at all is not a contradiction — the reduction that produced it collapsed them, so there is nothing to name. An observation that declares nothing is passed through unlabelled, and the container falls back to positional names.
    """
    if raw_data is None or not dims:
        return raw_data
    if not isinstance(raw_data, xr.DataArray) and hasattr(raw_data, "ys"):
        own_ts = getattr(raw_data, "ts", None)
        names = getattr(raw_data, "variable_names", None)
        labelled = observation_dataarray(raw_data.ys, dims, nodes, times if own_ts is None else own_ts, names, name=name)
        if isinstance(labelled, xr.DataArray):
            if isinstance(raw_data, ObservationResult) and raw_data.keys() <= {"ys", "ts", "variable_names"}:
                return labelled
            try:
                raw_data.ys = labelled
            except (AttributeError, TypeError, dataclasses.FrozenInstanceError):
                pass
        return raw_data
    if isinstance(raw_data, xr.DataArray):
        return raw_data
    try:
        a = np.asarray(raw_data)
    except (ValueError, TypeError):
        return raw_data
    if a.dtype == object or a.ndim == 0 or a.size == 0:
        return raw_data
    if a.ndim != len(dims):
        raise ValueError(
            f"observation {name or '<unnamed>'!r} declares {len(dims)} axis/axes {tuple(dims)} but its "
            f"value has {a.ndim} with shape {a.shape}. Correct the observation's `dims:` to the shape its "
            f"pipeline actually returns, or remove it and let the container fall back to positional names."
        )

    dims = [str(d) for d in dims]
    return xr.DataArray(a, dims=dims, coords=fitting_labels(dims, a.shape, times, variables, nodes))


def known_observation_dims(source) -> dict:
    """The axis names of each of *source*'s observations whose axes are known, keyed by observation name: those it declares, else those tvbo follows through what it computes (:func:`tvbo.generate.backends.tvboptim.axes.observation_dims`), so the container can name them instead of writing an unnamed placeholder dim that no reader can select on.

    Labelling is a convenience over an already-finished compute, so it never costs a run: an observation the follower refuses (a ``ValueError``, as a declared ``dims:`` whose rank contradicts what is computed or a reduction the resolver rejects) yields no names, logged rather than swallowed, and the caller falls back to its positional template rather than throwing out of ``save()`` and discarding the result.
    """
    from tvbo.generate.backends.tvboptim.axes import observation_dims

    try:
        return observation_dims(source)
    except ValueError as exc:
        logger.warning("could not resolve the observations' axes (%s); saving them unlabelled", exc)
        return {}


def host_reduced_to_observations(name, out):
    """Wrap a cross-trial (``reduce: trials``) pipeline result as named ``xr.DataArray``s.

    ``out`` is what the host-side stage returned: an array-like, or a flat dict of array-likes. A single-entry dict stores under the observation's own ``name``; a multi-entry dict stores each entry under ``<name>_<key>``. Nested dicts are refused — the stage contract is arrays.
    """
    if isinstance(out, dict):
        if any(isinstance(v, dict) for v in out.values()):
            raise TypeError(f"reduce: trials stage {name!r} returned a nested dict; return array-likes")
        if len(out) == 1:
            return {name: xr.DataArray(np.asarray(next(iter(out.values()))), name=name)}
        return {f"{name}_{k}": xr.DataArray(np.asarray(v), name=f"{name}_{k}") for k, v in out.items()}
    return {name: xr.DataArray(np.asarray(out), name=name)}


def sampled(observation, output: str | None = None):
    """What a sweep keeps of one cell's *observation*: its array, or the *output* of its pipeline by that name, with its sampling times, and without what else the pipeline computed. The variable names belong to the observation's own array, so another output has none. A bare array stays as it is."""
    if not hasattr(observation, "ys"):
        return observation
    ys = observation.ys
    if output and output in getattr(observation, "keys", tuple)():
        ys = observation[output]
    names = getattr(observation, "variable_names", None) if ys is observation.ys else None
    return ObservationResult(ys=ys, ts=getattr(observation, "ts", None), variable_names=names)


class ObservationResult(Bunch):
    """Result from an observation pipeline with named outputs.

    Exposes pipeline outputs as attributes (e.g., result.psd, result.frequencies) while maintaining NativeSolution-like interface (.data, .time, .dt).
    """

    @property
    def data(self):
        """Primary data output (alias for ys)."""
        return getattr(self, "ys", None)

    @property
    def time(self):
        """Time array (alias for ts)."""
        return getattr(self, "ts", None)

    def _pytree_leaves(self) -> dict:
        return {k: v for k, v in self.items() if k != "variable_names"}

    def _pytree_static(self) -> str:
        """The names of the variables a ``[time, variable, node]`` output keeps, static as a tvboptim solution's are, so a result carrying them passes through ``jax.jit``."""
        if "variable_names" not in self:
            return ""
        names = self["variable_names"]
        return json.dumps(None if names is None else list(names))

    @classmethod
    def _pytree_build(cls, static, leaves):
        result = cls(leaves)
        if static:
            names = json.loads(static)
            result["variable_names"] = None if names is None else tuple(names)
        return result


def recorded_observation_names(result) -> set:
    """Observation names to persist: leaves plus anything flagged ``record``.

    An observation is recorded when it is either explicitly ``record: true`` or *terminal* — not consumed as a ``source`` by another observation or by an optimization loss. ``record: false`` always drops it. This keeps final results (a fitted FC, an effective-frequency map) while omitting intermediates (a raw BOLD feeding an FC, an FC feeding a loss), which are recomputable from the recipe in the sidecar. Falls back to keeping every observation when the experiment carries no observation definitions.
    """
    exp = result.source
    obs_defs = getattr(exp, "observations", None) or {}
    present = set(getattr(result, "observations", None) or {})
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
