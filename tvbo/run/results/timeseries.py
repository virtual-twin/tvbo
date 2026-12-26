"""A recorded trajectory with its axes, and what is computed from it and drawn of it."""

import logging
from copy import deepcopy
from typing import ClassVar

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import tvbo.run.results.xarray_pytrees  # noqa: F401 – registers xr types as JAX pytrees
from tvbo.run.results.labels import declared_mode_axis, fitting_labels
from tvbo.specify.pytree import Pytree, format_pytree_as_string

logger = logging.getLogger(__name__)


def trajectory(data, time=None, variables=None, nodes=None, modes: int | None = None) -> xr.DataArray:
    """*data*, the ``(time, variable, node[, mode])`` window a backend recorded or a leading part of those axes, named and labelled.

    Every backend's trajectory has these axes, a model of one variable or a network of one node included, so a value is always selected by name. The mode axis is there only for a model that declares modes (`declared_mode_axis`). An axis takes its labels only where there are as many of them as it is wide, and is numbered otherwise: a monitor may reduce an axis or replace it, such as the regions by one average or by sensors.
    """
    data, dims = declared_mode_axis(np.asarray(data), modes)
    numbered = {dim: list(range(width)) for dim, width in zip(dims[1:], data.shape[1:], strict=True)}
    return xr.DataArray(data, dims=dims, coords=numbered | fitting_labels(dims, data.shape, time, variables, nodes))


class TimeSeries(Pytree):
    """Time-series dataType with JAX pytree support, domain-specific analysis, and visualization methods.

    `sample_period` is a leaf, not metadata, because it may hold a tracer such as ``state.dt`` inside `jit`; so is the network, a pytree of its own.
    """

    LEAVES: ClassVar[tuple[str, ...]] = ("time", "data", "network", "sample_period")
    STATIC: ClassVar[tuple[str, ...]] = ("title", "labels_dimensions", "units")

    def __init__(
        self,
        time,
        data,
        network=None,
        title="TimeSeries",
        sample_period=None,
        labels_dimensions=None,
        units=None,
    ):
        """labels_dimensions: Specific labels for each dimension for the data stored in this timeseries. A dictionary containing mappings of the form {'dimension_name' : [labels for this dimension] } units: Dictionary mapping dimension names to their units, e.g., {'time': 'ms', 'state': 'mV', 'region': None, 'mode': None}."""
        # 1. Essential Data
        self.time = time
        self.data = data
        self.labels_dimensions = {} if labels_dimensions is None else labels_dimensions

        # 2. Metadata
        self.title = title
        self.network = network

        # 3. Time Settings
        self.sample_period = self.dt = sample_period
        self.sample_period_unit = "ms"  # Default unit is milliseconds (ms)

        # 4. Units for each dimension
        self.units = units or {
            "time": "ms",
            "state": None,  # Typically mV, V, or dimensionless
            "region": None,  # Spatial units
            "mode": None,
        }

        # 5. Internal Configurations
        self.labels_ordering = ("Time", "State Variable", "Space", "Mode")

    @property
    def ndim(self):
        """Number of dimensions of the underlying data array."""
        return self.data.ndim

    @property
    def shape(self):
        """Shape of the underlying data array."""
        return self.data.shape

    def __repr__(self):
        return format_pytree_as_string(self, self.__class__.__name__, "", False, False)

    @property
    def time_unit(self):
        """Unit of the sample period (e.g. `"ms"`)."""
        return self.sample_period_unit

    def _labels_along(self, *axes: str) -> np.ndarray:
        """The labels held for the first of *axes* that has any, a bare label as an array of one."""
        held = self.labels_dimensions if isinstance(self.labels_dimensions, dict) else {}
        labels = next((held[axis] for axis in axes if held.get(axis) is not None), [])
        return np.array([labels] if isinstance(labels, (str, bytes)) else list(labels))

    @property
    def space_labels(self):
        """The labels of the regions, empty where none are held; ``Region`` is read as another name of the ``Space`` axis."""
        return self._labels_along(self.labels_ordering[2], "Region")

    @property
    def variables_labels(self):
        """The labels of the state variables, empty where none are held."""
        return self._labels_along(self.labels_ordering[1])

    @property
    def sample_rate(self):
        """:returns samples per second [Hz]"""
        if self.sample_period_unit in ("s", "sec"):
            return 1.0 / self.sample_period
        elif self.sample_period_unit in ("ms", "msec"):
            return 1000.0 / self.sample_period
        elif self.sample_period_unit in ("us", "usec"):
            return 1000000.0 / self.sample_period
        else:
            raise ValueError(f"{self.sample_period_unit} is not a recognized time unit")

    @property
    def sample_period_ms(self):
        """:returns sample_period is ms"""
        if self.sample_period_unit in ("s", "sec"):
            return 1000 * self.sample_period
        elif self.sample_period_unit in ("ms", "msec"):
            return self.sample_period
        elif self.sample_period_unit in ("us", "usec"):
            return self.sample_period / 1000.0
        else:
            raise ValueError(f"{self.sample_period_unit} is not a recognized time unit")

    def summary_info(self):
        """Gather scientifically interesting summary information from an instance of this datatype."""
        summary = {
            "Time-series type": self.__class__.__name__,
            "Time-series name": self.title,
            "Dimensions": self.labels_ordering,
            "Time units": self.sample_period_unit,
            "Sample period": self.sample_period,
            # "Start time": self.start_time,
            "Length": self.sample_period * self.data.shape[0],
        }
        return summary

    def _get_index_of_state_variable(self, sv_label):
        if sv_label not in self.variables_labels:
            raise IndexError(f"{sv_label} is not a state variable. Available state variables: {self.variables_labels}")

        sv_index = np.where(self.variables_labels == sv_label)[0][0]
        return sv_index

    def get_state(self, sv_label):
        """Extract one or more state variables by label.

        Args:
            sv_label: A single state-variable label, or a list/tuple/array of labels to select several at once.

        Returns:
            A new `TimeSeries` restricted to the selected state variable(s), with its state-variable labels updated accordingly.
        """
        if isinstance(sv_label, (list, tuple, np.ndarray)):
            indices = [self._get_index_of_state_variable(s) for s in sv_label]
            sv_data = self.data[:, indices, :, :]
            sv_labels = list(sv_label)
        else:
            sv_data = self.data[:, self._get_index_of_state_variable(sv_label), :, :]
            sv_labels = [sv_label]

        subspace_labels_dimensions = deepcopy(self.labels_dimensions)
        subspace_labels_dimensions[self.labels_ordering[1]] = sv_labels
        if sv_data.ndim == 3:
            sv_data = np.expand_dims(sv_data, 1)
        return self.duplicate(data=sv_data, labels_dimensions=subspace_labels_dimensions)

    def _get_indices_for_labels(self, list_of_labels):
        list_of_indices_for_labels = []
        for label in list_of_labels:
            space_index = np.where(self.space_labels == label)[0][0]
            list_of_indices_for_labels.append(space_index)
        return list_of_indices_for_labels

    def _check_space_indices(self, list_of_index):
        n_space = self.data.shape[2]
        for idx in list_of_index:
            if idx < 0 or idx >= n_space:
                raise IndexError(f"Space index {idx} out of range [0, {n_space})")

    def get_subspace_by_index(self, list_of_index, **kwargs):
        """Extract a spatial subset by region index.

        Args:
            list_of_index: Indices along the spatial (region) axis to keep.
            **kwargs: Additional keyword arguments forwarded to `duplicate`.

        Returns:
            A new `TimeSeries` containing only the selected regions, with its spatial labels updated accordingly.

        Raises:
            IndexError: If any index is outside the valid region range.
        """
        self._check_space_indices(list_of_index)
        subspace_data = self.data[:, :, list_of_index, :]
        subspace_labels_dimensions = deepcopy(self.labels_dimensions)
        subspace_labels_dimensions[self.labels_ordering[2]] = self.space_labels[list_of_index].tolist()
        if subspace_data.ndim == 3:
            subspace_data = np.expand_dims(subspace_data, 2)
        return self.duplicate(data=subspace_data, labels_dimensions=subspace_labels_dimensions, **kwargs)

    def copy(self):
        """Return a deep copy of the current instance."""
        return deepcopy(self)

    def convert_units(self, dimension, target_unit):
        """Convert units for a specific dimension and return a new TimeSeries.

        Parameters:
        -----------
        dimension : str
            Dimension to convert ('time', 'state', 'region', 'mode')
        target_unit : str
            Target unit to convert to

        Returns:
        --------
        TimeSeries
            New TimeSeries with converted values
        """
        # Define conversion factors (to base units)
        time_conversions = {
            "s": 1.0,
            "ms": 1e-3,
            "us": 1e-6,
            "ns": 1e-9,
            "sec": 1.0,
            "msec": 1e-3,
            "usec": 1e-6,
        }
        voltage_conversions = {"V": 1.0, "mV": 1e-3, "uV": 1e-6, "kV": 1e3}

        current_unit = self.units.get(dimension)
        if current_unit is None:
            raise ValueError(f"No unit specified for dimension '{dimension}'")

        # Select appropriate conversion dict
        if dimension == "time":
            conversions = time_conversions
        elif dimension == "state":
            conversions = voltage_conversions
        else:
            raise NotImplementedError(f"Unit conversion not implemented for dimension '{dimension}'")

        if current_unit not in conversions or target_unit not in conversions:
            raise ValueError(f"Unsupported unit conversion: {current_unit} -> {target_unit}")

        # Convert to base unit then to target unit
        scale_factor = conversions[current_unit] / conversions[target_unit]

        # Create new TimeSeries with converted values
        new_units = self.units.copy()
        new_units[dimension] = target_unit

        if dimension == "time":
            return self.duplicate(
                time=self.time * scale_factor,
                sample_period=(self.sample_period * scale_factor if self.sample_period else None),
                units=new_units,
            )
        elif dimension == "state":
            return self.duplicate(data=self.data * scale_factor, units=new_units)

    def duplicate(self, **kwargs):
        """Fast shallow-copy-based duplication with attribute update."""
        new_time = kwargs.get("time", self.time)
        # Recalculate sample_period if time changed and not explicitly provided
        if "sample_period" in kwargs:
            new_sample_period = kwargs["sample_period"]
        elif "time" in kwargs and len(new_time) > 1:
            # Time was changed, recalculate sample_period
            new_sample_period = float(new_time[1] - new_time[0])
        else:
            new_sample_period = self.sample_period

        new = self.__class__(
            time=new_time,
            data=kwargs.get("data", self.data),
            network=self.network,
            title=self.title,
            sample_period=new_sample_period,
            labels_dimensions=kwargs.get("labels_dimensions", self.labels_dimensions.copy()),
            units=kwargs.get("units", self.units.copy() if self.units else None),
        )
        return new

    # ── Domain-specific methods (analysis, visualization) ─────────────

    def get_state_variable(self, sv_label):
        """Evaluate a state variable or a symbolic expression of state variables.

        When `sv_label` is a list/tuple/array it behaves like `get_state`. When it is a string it is parsed as a symbolic expression whose free symbols are matched against existing state variables, allowing derived quantities such as `"E - I"` to be computed.

        Args:
            sv_label: A state-variable label, a collection of labels, or a symbolic expression string combining state-variable names.

        Returns:
            A new `TimeSeries` holding the evaluated state variable or expression, labelled with `sv_label`.
        """
        if isinstance(sv_label, (list, tuple, np.ndarray)):
            return self.get_state(sv_label)
        import math

        import sympy as sp

        from tvbo.specify.equations.symbols import BUILTIN_SHADOW

        exp = BUILTIN_SHADOW.parse(sv_label, evaluate=False)
        data = {}
        for s in exp.free_symbols:
            data[str(s)] = self.data[:, self._get_index_of_state_variable(str(s)), :, :]
        data.update({"math": math})
        sv_data = eval(sp.pycode(exp), data)
        subspace_labels_dimensions = deepcopy(self.labels_dimensions)
        subspace_labels_dimensions[self.labels_ordering[1]] = [sv_label]
        if sv_data.ndim == 3:
            sv_data = np.expand_dims(sv_data, 1)
        return self.duplicate(data=sv_data, labels_dimensions=subspace_labels_dimensions)

    def plot(self, ax=None, axis_labels=False, legend=True, title=None, **kwargs):
        """Plot the time series, or a state-space trajectory of its variables.

        By default each state variable is drawn against time. Passing `type="statespace"` (or an equivalent alias such as `"phase"` or `"trajectory"`) instead plots one state variable against another for a chosen region and mode.

        Args:
            ax: Existing Matplotlib axes to draw on. When omitted, a new figure and axes are created and the figure is returned.
            axis_labels: Whether to label the x-axis with the time unit.
            legend: Whether to draw a legend (ignored for single-variable plots).
            title: Optional axes title.
            **kwargs: Additional options forwarded to Matplotlib's `plot`, plus recognised keys such as `type`, `region`, `mode`,
                `state_variables`, `labels`, and `label`.

        Returns:
            The created Matplotlib figure when `ax` was not supplied, otherwise
            `None`.

        Raises:
            ValueError: If a state-space plot is requested with fewer than two state variables, or the data shape is unsupported.
        """
        plot_type = kwargs.pop("type", "timeseries")
        if not ax:
            fig, ax = plt.subplots()
            return_fig = True
        else:
            return_fig = False

        if title:
            ax.set_title(title)

        if plot_type in {
            "statespace",
            "state-space",
            "phase",
            "phase_space",
            "trajectory",
        }:
            region = kwargs.pop("region", 0)
            mode = kwargs.pop("mode", 0)
            sv_labels = kwargs.pop("state_variables", None) or kwargs.pop("state_variables_labels", None)

            n_svar = self.data.shape[1] if len(self.data.shape) > 1 else 1
            if sv_labels:
                if isinstance(sv_labels, str):
                    sv_labels = [sv_labels]
                indices = [self._get_index_of_state_variable(s) for s in sv_labels]
            else:
                indices = list(range(min(2, n_svar)))
                sv_labels = (
                    self.labels_dimensions.get("State Variable", None) if isinstance(self.labels_dimensions, dict) else None
                )
                if sv_labels:
                    sv_labels = [sv_labels[i] for i in indices]

            if len(indices) < 2:
                raise ValueError("State-space plot requires at least two state variables")

            data = self.data
            if data.ndim == 4:
                x = data[:, indices[0], region, mode]
                y = data[:, indices[1], region, mode]
            elif data.ndim == 3:
                x = data[:, indices[0], region]
                y = data[:, indices[1], region]
            elif data.ndim == 2:
                x = data[:, indices[0]]
                y = data[:, indices[1]]
            else:
                raise ValueError("Unsupported data shape for state-space plot")
            ax.plot(x, y, **kwargs)

            if sv_labels and len(sv_labels) >= 2:
                ax.set_xlabel(str(sv_labels[0]))
                ax.set_ylabel(str(sv_labels[1]))
            else:
                ax.set_xlabel("x")
                ax.set_ylabel("y")

            if return_fig:
                plt.close()
                return fig
            return None

        n_svar = self.data.shape[1] if len(self.data.shape) > 1 else 1
        uses_modes = len(self.data.shape) > 3 and self.data.shape[3] > 1
        if uses_modes:
            logger.info("Plotting only first mode by default")

        if "labels" in kwargs.keys():
            labels = kwargs.pop("labels")
        else:
            labels = [
                (self.labels_dimensions["State Variable"][i] if "State Variable" in self.labels_dimensions else None)
                for i in range(n_svar)
            ]
        label = kwargs.pop("label", None)
        for i in range(n_svar):
            ax.plot(
                self.time,
                self.data[:, i, :, 0] if len(self.data.shape) > 1 else self.data,
                label=label or labels[i],
                **kwargs,
            )

        ax.set_xlabel(f"time [{self.units['time']}]")

        if n_svar == 1 and self.labels_dimensions:
            ylabel = (
                self.labels_dimensions.get("State Variable", ["X"])[0] if isinstance(self.labels_dimensions, dict) else "X"
            )
            ax.set_ylabel(ylabel)
            legend = False
        else:
            ax.set_ylabel("X")

        if axis_labels:  # ?
            ax.set_xlabel(self.units["time"])
        if legend and any(labels):
            ax.legend(loc="upper right", fontsize="smaller")
            handles, labels = ax.get_legend_handles_labels()
            unique = list(dict(zip(labels, handles, strict=True)).items())  # Keep only the last occurrence of each label
            ax.legend(
                [handle for _, handle in unique],
                [label for label, _ in unique],
                loc="upper right",
            )
        if return_fig:
            plt.close()
            return fig

    def cut_transient(self, start_time):
        """Drop the initial transient before a given time.

        Args:
            start_time: Time value; all samples strictly before it are removed.

        Returns:
            A new `TimeSeries` starting at the first sample at or after
            `start_time`.
        """
        start_index = jnp.searchsorted(self.time, start_time, side="left")

        # Avoid deepcopy to prevent JAX tracer leaks - manually construct new instance
        ts_cut = self.__class__(
            time=self.time[start_index:],
            data=self.data[start_index:],
            network=self.network,
            title=self.title,
            sample_period=self.sample_period,
            labels_dimensions=self.labels_dimensions,
            units=self.units,
        )
        return ts_cut

    def subset(self, start, end):
        """Restrict the time series to a `[start, end]` time window.

        Args:
            start: Start time of the window (inclusive).
            end: End time of the window (inclusive).

        Returns:
            A new `TimeSeries` covering only samples within the window.
        """
        start_index = np.searchsorted(self.time, start, side="left")
        end_index = np.searchsorted(self.time, end, side="right")

        ts_subset = deepcopy(self)
        ts_subset.time = self.time[start_index:end_index]
        ts_subset.data = self.data[start_index:end_index]
        return ts_subset

    def exclude_region(self, region):
        """Return a copy with one region removed.

        Args:
            region: The region to drop, given either as an integer index along the spatial axis or as a region label.

        Returns:
            A new `TimeSeries` without the specified region.
        """
        if isinstance(region, int):
            region_index = region
        else:
            region_index = self.get_region_index(region)
        data = np.delete(self.data, region_index, axis=2)
        labels_dimensions = deepcopy(self.labels_dimensions)
        if "Region" in labels_dimensions:
            labels_dimensions["Region"].remove(region)
        return self.duplicate(data=data, labels_dimensions=labels_dimensions)

    def calculate_frequency(self, state_variable=None, region=0, mode=0) -> float:
        """Calculate the dominant frequency of the time series data using FFT.

        Returns:
            float: Dominant frequency in Hz.
        """
        ts = self
        if ts.data.shape[1] > 1:
            ts = self.get_state_variable(state_variable)
        data = ts.data[:, 0, region, mode]
        if data.ndim != 1:
            raise ValueError("Data must be one-dimensional to calculate frequency.")
        if not hasattr(self, "time"):
            raise AttributeError("Time information is missing in the TimeSeries object.")

        sampling_interval = ts.sample_period_ms / 1000
        fft_result = np.fft.fft(data)
        fft_amplitude = np.abs(fft_result)  # Magnitude of the FFT
        fft_freqs = np.fft.fftfreq(len(data), d=sampling_interval)

        # Only consider positive frequencies
        positive_freqs = fft_freqs[fft_freqs >= 0]
        positive_amplitudes = fft_amplitude[fft_freqs >= 0]

        # Find the dominant frequency
        dominant_frequency = positive_freqs[np.argmax(positive_amplitudes)]

        return dominant_frequency

    def get_region_index(self, region_label):
        """Return the spatial-axis index of a region given its label.

        Args:
            region_label: The region label to look up.

        Returns:
            The integer index of the region within the `"Region"` labels.
        """
        return list(self.labels_dimensions["Region"]).index(region_label)

    def get_region(self, region_label):
        """Extract a single region by label.

        Args:
            region_label: The label of the region to keep.

        Returns:
            A new `TimeSeries` containing only the selected region.
        """
        region_index = self.get_region_index(region_label)
        roi_data = self.data[:, :, region_index : region_index + 1, :]

        subspace_labels_dimensions = deepcopy(self.labels_dimensions)
        subspace_labels_dimensions[self.labels_ordering[2]] = [region_label]

        return self.duplicate(data=roi_data, labels_dimensions=subspace_labels_dimensions)
