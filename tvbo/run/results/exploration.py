"""The results of a sweep, by the axes it ran over."""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from tvbo.run.results.grid import axis_points_dataarray, axis_size, cells_to_grid, label_cells
from tvbo.specify.pytree import Bunch
from tvbo.specify.records import slot_of


class ExplorationResult(Bunch):
    """What a sweep computed, one entry per cell, every axis named.

    Attributes:
        name: The exploration's name.
        axes: One entry per swept axis: its ``name``, ``explored_values`` and number of points ``n``.
        results: The observable of each cell, as `label_cells` names it: the cells first, by the swept value where one axis is swept, then a cell's own axes. ``as_grid()`` gives each swept axis a dimension.
        observable: The observable's name.
        observations: Each recorded observation, as ``as_grid()`` gives the observable.
        output_names: The names on ``results``' ``variable`` axis.
        shape: The number of points on each swept axis.
        optimal: The cell of the smallest value, its ``value``, ``flat_index`` and swept ``parameters``, where each cell holds one number.
    """

    def __init__(
        self,
        name=None,
        results=None,
        axes=None,
        observable=None,
        dt=None,
        output_names=None,
        observations=None,
        cell_coords=None,
        is_shard=None,
        axis_points=None,
        cell_count=None,
        dims=None,
        times=None,
        nodes=None,
        n_trials=1,
        observation_dims=None,
        **kwargs,
    ):
        """A sweep's results, labelled against the axes that produced them.

        ``dims`` are the axes one cell's ``results`` value is declared to have, ``n_trials`` the length of the ensemble axis before them, if any, ``nodes`` the network's node labels, and ``times`` the samples of its ``time`` axis; without ``times`` they are the measurement clock of step ``dt``, whose first sample stands one step in. A producer that already holds a ``DataArray`` passes it as it is.

        ``cell_coords`` (``{axis: (n_cell,) array}``) is each cell's actual parameter values, set for EVERY keyed sweep — a whole grid as much as one array task's slice. It drives placement by value in ``as_grid``: into the rectangular grid for a full product, onto a flat ``point`` dim for a subset. It is NOT a shard marker, and reading it as one cost every local sweep its provenance sidecar.

        ``is_shard`` is that marker, declared by the producer — the generated script holds ``kwargs['shard']`` and ``kwargs['limit']`` and the sweep they slice. ``None`` means undeclared, and ``is_partial_shard`` falls back to counting cells. Nothing downstream can re-derive it reliably: a branch shard's axis ``n`` is taken from the already-sliced index, so the slice looks complete.

        ``cell_count`` (``(run, total)``) is how many cells this result holds and how many the whole sweep has, counted by the producer on the sweep it built, so a run that took a shard or a ``--limit`` sample can say what it took; ``None`` where the producer does not count.

        ``axis_points`` (``{axis: (n_point, ...) array}``) is the materialised points of each ARRAY-valued axis — only the producer holds them, and the point-index coordinate such an axis sweeps on is meaningless without them. Kept as keyed ``DataArray`` sidecars (see :func:`axis_points_dataarray`); scalar axes carry nothing extra and are dropped here, so the producer may hand over its whole axis table.

        ``observation_dims`` (``{observation: axis names}``) names the axes one cell's value of each observation has, for a producer that hands over plain arrays.
        """
        super().__init__(**kwargs)
        self.name = name
        self.axes = axes or []
        self.observable = observable
        self.dt = dt
        self.output_names = output_names or []
        self.n_trials = n_trials
        self.is_shard = is_shard
        self.cell_count = tuple(int(c) for c in cell_count) if cell_count is not None else None
        self.cell_coords = cell_coords
        self.axis_points = {
            str(k): axis_points_dataarray(str(k), v)
            for k, v in (axis_points or {}).items()
            if v is not None and np.asarray(v).ndim > 1
        }
        if results is not None and not hasattr(results, "dims"):
            results = label_cells(
                results,
                self.axes,
                cell_coords,
                name=observable or None,
                dims=dims,
                times=times,
                variables=output_names or None,
                nodes=nodes,
                n_trials=n_trials,
            )
            if dt and "time" in results.dims and "time" not in results.coords:
                results = results.assign_coords(time=np.arange(1, results.sizes["time"] + 1) * dt)
        self.results = cells_to_grid(results, self.axes) if results is not None and len(self.axes) == 1 else results
        self.observations = {
            k: v
            if v is None or hasattr(v, "dims")
            else cells_to_grid(label_cells(v, self.axes, cell_coords, name=k, dims=(observation_dims or {}).get(k)), self.axes)
            for k, v in (observations or {}).items()
        }
        self._apply_axis_reductions()
        self.shape = tuple(axis_size(ax) for ax in self.axes)
        self._find_optimal()

    @property
    def is_timeseries(self) -> bool:
        """Whether each cell's result is a course in time."""
        return self.results is not None and "time" in self.results.dims

    @staticmethod
    def _reduce_dataarray(da, dim, stat):
        """Collapse ``da`` along the named ``dim`` by ``stat`` (keyed by dim name).

        Supports ``mean``, ``sum``, ``std``, ``median`` and ``sem`` (the standard error of the mean, ``std`` along the dim divided by ``sqrt(n)``).
        """
        stat = str(stat).lower()
        if stat == "mean":
            return da.mean(dim=dim)
        if stat == "sum":
            return da.sum(dim=dim)
        if stat == "std":
            return da.std(dim=dim)
        if stat == "median":
            return da.median(dim=dim)
        if stat == "sem":
            return da.std(dim=dim) / np.sqrt(da.sizes[dim])
        raise ValueError(f"unknown ExplorationAxis.reduce statistic {stat!r}; expected one of: mean, sum, std, sem, median")

    def _apply_axis_reductions(self):
        """Collapse every axis marked ``reduce`` by its statistic, by name, in each observation that has it, and drop it from ``axes``; an observation without it is left as it is."""
        reduced = {slot_of(ax, "name"): slot_of(ax, "reduce") for ax in self.axes if slot_of(ax, "reduce")}
        for dim, stat in reduced.items():
            for k, da in self.observations.items():
                if dim in getattr(da, "dims", ()):
                    self.observations[k] = self._reduce_dataarray(da, dim, stat)
        self.axes = [ax for ax in self.axes if slot_of(ax, "name") not in reduced]

    def best_cells(self, criterion: str, mode: str = "min", count: int | None = None, fraction: float | None = None) -> dict:
        """The swept values of the best cells by *criterion*, best first, as ``{axis name: (k,) array}``, an axis whose points are arrays giving its ``(k, ...)`` points and not their indices.

        *criterion* names the exploration's observable or one of its recorded observations, one number per cell; under *mode* ``min`` the smallest value ranks first and under ``max`` the largest, ties in cell order. *count* cells are taken, or with *fraction* the floor of that share of all cells, at least one. A cell whose value is not a number is never chosen. The values are read off the labelled grid, so each belongs to the cell it was computed in whatever the axis order.

        Raises:
            ValueError: When neither *count* nor *fraction* is given, or *criterion* is neither the observable nor a recorded observation, is not one number per cell, or fewer cells than asked for have a value.
        """
        if criterion == self.observable:
            grid = self.as_grid()
        elif criterion in self.observations:
            grid = self.observations[criterion]
        else:
            raise ValueError(
                f"exploration {self.name!r}: criterion {criterion!r} is neither its observable {self.observable!r} nor one of its recorded observations {sorted(self.observations)}."
            )
        axes = self._swept()
        if grid is None or not set(grid.dims) <= {*axes, "point"} or not all(axis in grid.coords for axis in axes):
            raise ValueError(
                f"exploration {self.name!r}: criterion {criterion!r} is not one number per cell; its axes are {tuple(getattr(grid, 'dims', ()))}."
            )
        cells = xr.DataArray(np.asarray(grid.data, dtype=float), dims=grid.dims, coords=grid.coords).stack(
            _cell=list(grid.dims)
        )
        values = cells.values
        if count is None and fraction is None:
            raise ValueError(
                f"exploration {self.name!r}: the best cells by {criterion!r} are counted by `count` or `fraction`, and neither is given."
            )
        if count is None:
            count = max(1, int(np.floor(float(fraction) * values.size)))
        order = np.argsort(values if str(mode) == "min" else -values, kind="stable")
        order = order[np.isfinite(values[order])]
        if len(order) < count:
            raise ValueError(
                f"exploration {self.name!r}: {count} best cells by {criterion!r} were asked for, and only {len(order)} cells have a value."
            )
        chosen = cells.isel(_cell=order[:count])
        best = {axis: np.asarray(chosen[axis].values) for axis in axes}
        arrays = {axis: points.values for axis, points in self.axis_points.items() if points.ndim > 1}
        return {axis: arrays[axis][value] if axis in arrays else value for axis, value in best.items()}

    def as_grid(self):
        """The results with one dimension per swept axis, named by its parameter and holding its values, so a cell is found by ``sel`` whatever the axis order: ``g.sel(**{"ReducedWongWang.w": 0.5})``. A share of the sweep, such as one array task's, keeps its flat ``point`` dimension with each cell's swept values on it (:func:`cells_to_grid`). None without results."""
        return None if self.results is None else cells_to_grid(self.results, self.axes)

    def _swept(self) -> list:
        """The names of the swept axes."""
        return [slot_of(ax, "name") for ax in self.axes]

    def _find_optimal(self):
        """The cell of the smallest value, for results of one number per cell."""
        self.optimal = Bunch()
        if self.results is None or self.results.size == 0 or self.results.ndim > 1:
            return
        if not set(self.results.dims) <= {"point", *self._swept()}:
            return
        best = int(np.argmin(np.asarray(self.results.data)))
        cell = self.results[best] if self.results.ndim else self.results
        self.optimal.update(
            flat_index=best,
            value=float(cell),
            parameters=Bunch({str(k): v.item() for k, v in cell.coords.items()}),
        )

    def plot(self, figsize=None, sharex=True, ax=None, overlay=False, **kwargs):
        """Plot exploration results.

        For time series results: subplots for each parameter value by default, or a single overlaid axis when ``overlay=True`` or ``ax`` is given, since one set of axes holds no subplots.
        For scalar results: line plot (1D) or filled-contour heatmap (2D), drawn into ``ax`` if given.
        """
        if not self.is_timeseries:
            return self._plot_scalar(figsize=figsize, ax=ax, **kwargs)
        return self._plot_timeseries(figsize=figsize, sharex=sharex, ax=ax, overlay=overlay or ax is not None, **kwargs)

    def _plot_timeseries(self, figsize=None, sharex=True, ax=None, overlay=False, **kwargs):
        """Every cell's course in time, each on its own axes, or all on one with *overlay*."""
        cells = self.results if self.results.dims[0] != "time" else self.results.expand_dims("run")
        lead = cells.dims[0]
        label = self.observable or ", ".join(self.output_names) or "output"
        time = cells.coords["time"].values if "time" in cells.coords else np.arange(cells.sizes["time"])
        values = cells.coords[lead].values if lead in cells.coords else np.arange(cells.sizes[lead])

        given = ax is not None
        if overlay:
            fig, ax = (ax.figure, ax) if given else plt.subplots(figsize=figsize or (8, 4))
            axes = [ax] * len(values)
        else:
            fig, grid = plt.subplots(len(values), 1, figsize=figsize or (12, 2 * len(values)), sharex=sharex, squeeze=False)
            axes = grid[:, 0]
        for cell, (panel, value) in enumerate(zip(axes, values, strict=True)):
            lines = panel.plot(
                time,
                np.asarray(cells.isel({lead: cell}).transpose("time", ...)).reshape(len(time), -1),
                **{"alpha": 0.7, **kwargs},
            )
            if overlay:
                lines[0].set_label(f"{lead}={value:.4g}")
            else:
                panel.set_ylabel(f"{lead}={value:.4g}")
        axes[-1].set_xlabel("Time")
        if overlay:
            ax.set_ylabel(label)
            ax.set_title(self.name or label)
            ax.legend(frameon=False)
        else:
            fig.suptitle(f"{self.name}: {label}" if self.name else label)
        if not given:
            fig.tight_layout()
            plt.close(fig)
        return fig

    def _plot_scalar(self, figsize=None, ax=None, cmap="viridis", levels=20, colorbar=True, **kwargs):
        """One number per cell, as a line over one swept axis or filled contours over two."""
        grid = self.as_grid()
        if grid is None or grid.ndim not in (1, 2):
            return None
        fig, ax = plt.subplots(figsize=figsize or (8, 4 if grid.ndim == 1 else 6)) if ax is None else (ax.figure, ax)
        at = [grid.coords[dim].values if dim in grid.coords else np.arange(grid.sizes[dim]) for dim in grid.dims]
        ax.set_xlabel(grid.dims[0])
        ax.set_title(self.name or "Exploration")
        if grid.ndim == 1:
            ax.plot(*at, np.asarray(grid), "o-", **kwargs)
            ax.set_ylabel(self.observable or "value")
            return fig
        contours = ax.contourf(*at, np.asarray(grid).T, levels=levels, cmap=cmap, **kwargs)
        ax.set_ylabel(grid.dims[1])
        if colorbar:
            fig.colorbar(contours, ax=ax, label=self.observable or "value", shrink=0.7)
        return fig

    def slice(self, **fixed_params):
        """The grid at the point nearest each of *fixed_params*, given by axis name: ``result.slice(G=0.5)``."""
        grid = self.as_grid()
        return None if grid is None else grid.sel(fixed_params, method="nearest")

    def __repr__(self):
        shape_str = "x".join(str(s) for s in self.shape) if self.shape else "empty"
        if self.is_timeseries:
            ts_shape = tuple(self.results.shape) if self.results is not None else ()
            return f"ExplorationResult(name='{self.name}', grid={shape_str}, timeseries={ts_shape})"
        opt_str = f", optimal={self.optimal.value:.4f}" if hasattr(self.optimal, "value") else ""
        return f"ExplorationResult(name='{self.name}', shape={shape_str}{opt_str})"
