"""What a spiking run records beside its trajectory: the spikes of each population, their rates, and the state inside its synapses."""

from __future__ import annotations

import numpy as np
import xarray as xr

from tvbo.specify.elaboration.outputs import container_name


def spiking_variables(extras) -> dict:
    """The container variables of what a spiking run reported in *extras*, empty for any other run.

    A population is named by the same file-safe name everywhere, so a rate selected by population leads to its raster: ``spikes__<population>__t`` and ``__i`` hold the time and the neuron of every spike, each population on an axis of its own, and ``population__firing_rate`` and ``population__size`` share the axis ``population``. ``synapse__<population>__<variable>`` is the population mean of a synapse's inner state on the clock it was measured on.
    """
    variables = {}
    spikes = extras.get("spikes") or {}
    names = [container_name(population) for population in spikes]
    for name, raster in zip(names, spikes.values(), strict=True):
        for column, recorded in (("t", "t_ms"), ("i", "i")):
            variables[f"spikes__{name}__{column}"] = xr.DataArray(
                np.asarray(raster.get(recorded), dtype=float), dims=[f"spike__{name}"]
            )
    if spikes:
        for variable, recorded, missing in (("firing_rate", "rates", np.nan), ("size", "sizes", 0)):
            if by_population := extras.get(recorded):
                variables[f"population__{variable}"] = xr.DataArray(
                    np.asarray([by_population.get(population, missing) for population in spikes], dtype=float),
                    dims=["population"],
                    coords={"population": names},
                )
    for population, state in (extras.get("synapse_state") or {}).items():
        name = container_name(population)
        clock = f"syntime__{name}"
        for variable, values in state["vars"].items():
            variables[f"synapse__{name}__{variable}"] = xr.DataArray(
                np.asarray(values, dtype=float), dims=[clock], coords={clock: np.asarray(state["t_ms"], dtype=float)}
            )
    return variables


def spiking_attributes(extras) -> dict:
    """What the container states of a spiking run: its populations, its window, and that a spike time counts from the start of the measurement, so spikes of the settle carry negative times."""
    attributes = {}
    if extras.get("spikes"):
        attributes["populations"] = [container_name(population) for population in extras["spikes"]]
        attributes |= {
            name: float(extras[name]) for name in ("duration_ms", "dt_ms", "transient_ms") if extras.get(name) is not None
        }
        attributes["spike_time_origin"] = "measurement"
    if extras.get("synapse_state"):
        attributes["synapse_recorded"] = [container_name(population) for population in extras["synapse_state"]]
    return attributes
