"""The trajectory of one run with its observations."""

import numpy as np
import xarray as xr

from tvbo.run.results.observations import observation_dataarray
from tvbo.run.results.timeseries import TimeSeries, trajectory
from tvbo.specify.pytree import Bunch


class SimulationResult:
    """Output from a single simulation run with its computed observations.

    Stores simulation data as an ``xr.DataArray`` with named dimensions (time, variable, node[, mode][, trial]). Observations are bound to the simulation that produced them.

    Accepts both new-style (``data=xr.DataArray``) and legacy (``result=NativeSolution, state_names=[...]``) constructor signatures for backward compatibility with generated template code.

    Attributes:
    ----------
    data : xr.DataArray or None
        Simulation data with named dims and coords.
    observations : dict
        Computed observations from this simulation (BOLD, FC, etc.).
    transient : SimulationResult or None
        The run's own settling window, as a view on the same buffer — never a second run.
    """

    def __init__(
        self,
        data=None,
        observations=None,
        transient=None,
        *,
        result=None,
        state_names=None,
        nodes=None,
        observation_dims=None,
        units=None,
        n_transient=0,
        **kwargs,
    ):
        self._extras = {}
        self._timeseries = None
        self._units = units or {}  # {variable_name: unit_string}
        self._source = None  # back-reference to ExperimentResult (set externally)

        # ── Backward compat: accept old-style result= arg ──
        if result is not None and data is None:
            raw_data = result.data if hasattr(result, "data") else result
            raw_time = result.ts if hasattr(result, "ts") else None
            data = raw_data if isinstance(raw_data, xr.DataArray) else trajectory(raw_data, raw_time, state_names, nodes)
        elif data is not None and not isinstance(data, xr.DataArray):
            data = trajectory(data, None, state_names, nodes)

        # One buffer, cut by the marker: `.data` is the measured window, `.transient` its settling head, `.full` both. The slices are taken on access, so nothing is duplicated to hold them.
        self._n_transient = int(n_transient or 0)
        self._full = data
        self.data = data if self._n_transient <= 0 or data is None else data.isel(time=slice(self._n_transient, None))
        # Normalize observations to Bunch so both JAX and tvboptim results have dot-access: result.observations.BOLD_TVB  (not just dict indexing). Observations carry the axis names their reduction declared at codegen, bound to the SAME node labels the trajectory just got — the one place holding both.
        _odims = observation_dims or {}

        if observations:
            self.observations = Bunch(
                {k: observation_dataarray(v, _odims.get(k), nodes, name=k) for k, v in observations.items()}
            )
        else:
            self.observations = Bunch()
        # A backend that settles separately still hands its window over; it is reported as-is.
        self._explicit_transient = transient
        self._extras.update(kwargs)
        # Store state_names separately for cases with no data yet
        if state_names and not (data is not None and "variable" in getattr(data, "coords", {})):
            self._extras["state_names"] = state_names

    @property
    def units(self):
        """Unit mapping {variable_name: unit_string} for state/derived variables."""
        return self._units

    @property
    def full(self):
        """The whole integrated window, settle included, on the measurement clock (t <= 0 is the settle)."""
        return self._full

    @property
    def transient(self):
        """This run's settling window, or None when none was declared.

        A view on the same buffer `.data` reads, not a second simulation: `transient_time` marks part of ONE integration, and the marked head is cut here rather than integrated separately.
        """
        if self._explicit_transient is not None:
            return self._explicit_transient
        if self._n_transient <= 0 or self._full is None:
            return None
        out = SimulationResult(data=self._full.isel(time=slice(None, self._n_transient)), units=self._units)
        out._source = self._source
        return out

    # ── xarray delegation ─────────────────────────

    def sel(self, **kw):
        """Label-based selection returning a new SimulationResult."""
        out = SimulationResult(data=self.data.sel(**kw), units=self._units)
        out._source = self._source
        return out

    def isel(self, **kw):
        """Integer-based selection returning a new SimulationResult."""
        out = SimulationResult(data=self.data.isel(**kw), units=self._units)
        out._source = self._source
        return out

    @property
    def time(self):
        """Time values as numpy array (backward compatible)."""
        if self.data is not None and "time" in self.data.coords:
            return self.data.coords["time"].values
        return None

    @property
    def state_names(self):
        """State variable names from data coordinates."""
        if self.data is not None and "variable" in self.data.coords:
            v = self.data.coords["variable"].values
            return list(np.atleast_1d(v))
        return self._extras.get("state_names", [])

    @property
    def dims(self):
        """Dimension names of the data array."""
        if self.data is not None:
            return self.data.dims
        return ()

    @property
    def coords(self):
        """Coordinates of the data array."""
        if self.data is not None:
            return self.data.coords
        return {}

    # ── Backward compat: TimeSeries conversion ────

    def to_timeseries(self):
        """Convert to a full TimeSeries object for plotting and analysis.

        Returns:
        -------
        TimeSeries
            4D time series (Time, State Variable, Space, Mode)
        """
        if self._timeseries is not None:
            return self._timeseries

        if self.data is None:
            raise ValueError("No simulation data to convert")

        padded = self.data.expand_dims([d for d in ("node", "mode") if d not in self.data.dims])
        raw = np.asarray(padded.transpose("time", ..., "node", "mode").values)

        labels_dimensions = {}
        names = self.state_names
        if names:
            labels_dimensions["State Variable"] = names
        if self.data is not None and "node" in self.data.coords:
            labels_dimensions["Region"] = list(self.data.coords["node"].values)

        time = np.asarray(self.time) if self.time is not None else np.arange(raw.shape[0])
        dt = float(time[1] - time[0]) if len(time) > 1 else 1.0

        self._timeseries = TimeSeries(
            time=time,
            data=raw,
            sample_period=dt,
            labels_dimensions=labels_dimensions,
        )
        # Propagate extras that animate/plot helpers may need (e.g. graph from NetworkDynamics)
        for key in ("graph", "edge_data", "node_positions"):
            val = self._extras.get(key)
            if val is not None:
                setattr(self._timeseries, key, val)
        return self._timeseries

    def plot(self, ax=None, type="timeseries", **kwargs):
        """Plot simulation results.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to plot on (single-panel plots only).
        type : str
            Plot type: 'timeseries' (default), 'phase'/'state-space', 'vector_field', 'eeg', 'power_spectrum', 'raster'.
        **kwargs
            Forwarded to the underlying plot function in ``tvbo.report.plot``.
        """
        if type == "raster":
            return self.data.plot(**kwargs)
        if type in {"phase", "state-space", "trajectory"}:
            from tvbo.report.plot.phase import plot_phase

            return plot_phase(self, ax=ax, **kwargs)
        if type == "vector_field":
            from tvbo.report.plot.phase import plot_vector_field

            return plot_vector_field(self, ax=ax, **kwargs)
        if type == "eeg":
            from tvbo.report.plot.timeseries import plot_eeg

            return plot_eeg(self, ax=ax, **kwargs)
        if type == "power_spectrum":
            from tvbo.report.plot.timeseries import plot_power_spectrum

            return plot_power_spectrum(self, ax=ax, **kwargs)

        # Default: timeseries
        from tvbo.report.plot.timeseries import plot_timeseries

        return plot_timeseries(self, ax=ax, **kwargs)

    def animate(self, type=None, **kwargs):
        """Animate simulation results.

        Parameters
        ----------
        type : str or list of str, optional
            Single panel type:
                'network' — nodes colored by state on graph layout. 'phase' — trailing trajectory in phase space. 'timeseries' — evolving time-series traces. 'pendulum' — dual-panel: pendulum bob + timeseries.
                A state variable name — selects that variable, then animates.
            List of panel types for custom multi-panel layout: e.g. ``['pendulum_bob', 'timeseries']``,
                ``['phase', 'timeseries']``
            If None, auto-selects based on available metadata.
        **kwargs
            Forwarded to the animation function.

        Returns:
        -------
        matplotlib.animation.FuncAnimation
        """
        from tvbo.report.plot.animate import COMPOSITE_TYPES, PANEL_REGISTRY, animate_multi

        # List of panels → multi-panel animation
        if isinstance(type, list):
            return animate_multi(self, type, **kwargs)

        # Named composite type (e.g. 'pendulum' → ['pendulum_bob', 'timeseries'])
        if type in COMPOSITE_TYPES:
            return animate_multi(self, COMPOSITE_TYPES[type], **kwargs)

        _known_types = {"network", "phase", "timeseries", None}
        result = self
        if type not in _known_types and type not in PANEL_REGISTRY:
            # Treat as variable name selection
            result = self.sel(variable=type)
            type = None
        if type is None:
            type = result._resolve_animate_type()
        if type == "phase":
            from tvbo.report.plot.animate import animate_phase

            return animate_phase(result, **kwargs)
        if type == "timeseries":
            from tvbo.report.plot.animate import animate_timeseries

            return animate_timeseries(result, **kwargs)
        from tvbo.report.plot.animate import animate_network

        return animate_network(result, **kwargs)

    def _resolve_animate_type(self):
        """Pick the best animation type based on available metadata."""
        if self._extras.get("graph"):
            return "network"
        exp_result = self._source
        if exp_result is not None:
            experiment = getattr(exp_result, "source", None)
            if experiment is not None and getattr(experiment, "network", None) is not None:
                return "network"
        has_nodes = self.data is not None and "node" in getattr(self.data, "coords", {})
        if has_nodes:
            return "network"
        return "timeseries"

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        # Check extras first
        if name in self._extras:
            return self._extras[name]
        # Delegate to xarray DataArray (mean, sum, std, min, max, etc.)
        if self.data is not None and hasattr(self.data, name):
            return getattr(self.data, name)
        # What is computed from a trajectory (frequency, subsets, unit conversion) is the TimeSeries's.
        try:
            ts = self.to_timeseries()
        except (ValueError, AttributeError, RecursionError):
            raise AttributeError(name) from None
        if hasattr(ts, name):
            return getattr(ts, name)
        raise AttributeError(f"SimulationResult has no attribute '{name}'")

    def __repr__(self):
        n_obs = len(self.observations.keys()) if self.observations else 0
        shape = getattr(self, "data", None)
        shape_str = f"{tuple(shape.shape)}" if shape is not None else "empty"
        obs_str = f", {n_obs} observations" if n_obs > 0 else ""
        return f"SimulationResult{shape_str}{obs_str}"
