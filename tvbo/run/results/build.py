"""The one place a run's result is built, from what its program recorded.

A program, on whatever tool it runs, reports plain arrays, its *recording*: a mapping of

- ``data``, the trajectory over ``(time, variable, node[, mode])``, or a labelled array with axes of its own;
- ``time`` of each sample, by default on the measurement clock, where the settle ends at zero; a tool that counts from elsewhere gives the ``opening`` of the run on its own axis; and ``settle``, how long the run settles, by default as the experiment declares;
- ``step``, the integration step in the unit of ``time``, by default the experiment's;
- ``variables`` and ``nodes``, what those axes hold, and ``modes``, how many modes the model declares, by default the experiment's;
- ``observations`` by name, each an array, a number or a recording of its own;
- ``edge_data``, what the connections carried, by name over ``(time, edge)``, with ``edges``, the row of the ``source`` and of the ``target`` of each; and ``graph``, the network as the tool drew it;
- ``explorations`` by name, each the keywords of an `ExplorationResult`, with ``axes`` as the values of each swept parameter;
- ``continuations`` by name, each as `tvbo.run.results.continuation` states it;
- the ``name`` of the run and the ``units`` of its variables, by default the experiment's;
- any section of a result it computed itself (`RESULT_SECTIONS`), and anything else, which the result keeps under its name.

`experiment_result` labels it, cuts the settle and names the source, so the results of two tools differ in their numbers alone.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import xarray as xr

from tvbo.run.results.continuation import continuation_result
from tvbo.run.results.experiment import ExperimentResult
from tvbo.run.results.exploration import ExplorationResult
from tvbo.run.results.observations import _known_observation_dims, _observation_dataarray
from tvbo.run.results.simulation import SimulationResult
from tvbo.run.results.timeseries import trajectory
from tvbo.specify.elaboration.continuations import continued_dynamics
from tvbo.specify.elaboration.integration import declared_integration, integration_window
from tvbo.specify.elaboration.observations import on_the_measurement_clock
from tvbo.specify.elaboration.outputs import RESULT_SECTIONS
from tvbo.specify.pytree import Bunch
from tvbo.specify.records import keyed_items
from tvbo.specify.units.declared import experiment_units

_TRAJECTORY = (
    "data",
    "time",
    "settle",
    "opening",
    "step",
    "variables",
    "nodes",
    "modes",
    "observations",
    "edges",
    "edge_data",
    "graph",
    "name",
    "units",
)
"""The keys of a recording that describe its trajectory and are no result of their own."""


def experiment_result(recorded: Mapping, experiment=None) -> ExperimentResult:
    """The result of a run that recorded *recorded*, labelled as *experiment* declares it, or by *recorded* alone where no experiment describes the run."""
    sections = {name: recorded[name] for name in RESULT_SECTIONS.values() if name in recorded}
    if "integration" not in sections and ("data" in recorded or "observations" in recorded):
        sections["integration"] = simulation_result(recorded, experiment)
    if sections.get("integration") is not None:
        units = recorded["units"] if "units" in recorded else experiment_units(experiment)
        held = sections["integration"].data
        names = [] if held is None or "variable" not in held.coords else held.coords["variable"].values.tolist()
        sections["integration"]._units = {name: units[name] for name in names if units.get(name)}
    if "explorations" in sections:
        sections["explorations"] = Bunch(
            {name: _exploration(name, sweep, experiment) for name, sweep in sections["explorations"].items()}
        )
    if "continuations" in sections:
        declared = keyed_items(getattr(experiment, "continuations", None), "continuations")
        models = {str(name): continued_dynamics(experiment, continuation) for name, continuation in declared}
        sections["continuations"] = {
            name: continuation_result(branch, models.get(name)) for name, branch in sections["continuations"].items()
        }
    extras = {name: value for name, value in recorded.items() if name not in sections and name not in _TRAJECTORY}
    if "edge_data" in recorded:
        measured = sections["integration"].data
        ends = {end: ("edge", measured.node.values[rows]) for end, rows in recorded["edges"].items()}
        extras["edge_data"] = {
            name: xr.DataArray(
                course[-measured.sizes["time"] :], dims=("time", "edge"), coords={"time": measured.time, **ends}, name=name
            )
            for name, course in recorded["edge_data"].items()
        }
    name = recorded.get("name", getattr(experiment, "label", None))
    return ExperimentResult(**sections, **extras, source=experiment, name=name)


def simulation_result(recorded: Mapping, experiment=None) -> SimulationResult:
    """The trajectory of *recorded*, its settle apart, with the observations recorded beside it, each a trajectory of its own where it was recorded as one. A tool that orders the model's variables its own way has them put back in the order the model declares."""
    data, n_settle = recorded.get("data"), 0
    dynamics = getattr(experiment, "dynamics", None)
    declared = list(getattr(dynamics, "state_variables", None) or [])
    if data is not None and not isinstance(data, xr.DataArray):
        data = trajectory(
            data,
            recorded.get("time"),
            recorded.get("variables", declared or None),
            recorded.get("nodes", _node_labels(experiment)),
            recorded.get("modes", getattr(dynamics, "number_of_modes", None)),
        )
        held = data.coords["variable"].values.tolist()
        if held != declared and sorted(map(str, held)) == sorted(declared):
            data = data.sel(variable=declared)
    if data is not None and "time" in data.coords:
        step = recorded.get("step") or declared_integration(getattr(experiment, "integration", None), "step_size")
        settle = recorded["settle"] if "settle" in recorded else _declared_settle(experiment)
        data, n_settle = on_the_measurement_clock(data, settle, float(step), recorded.get("opening", -settle))
    drawn = {"graph": recorded["graph"]} if "graph" in recorded else {}
    return SimulationResult(
        data=data, observations=_observations(recorded.get("observations") or {}, experiment), n_transient=n_settle, **drawn
    )


def _declared_settle(experiment) -> float:
    """How long a run of *experiment* settles, zero where no experiment describes the run."""
    return 0.0 if experiment is None else integration_window(experiment)["transient_time"]


def _node_labels(experiment) -> list | None:
    """The labels of *experiment*'s nodes, where it has a network that labels them."""
    return getattr(getattr(experiment, "network", None), "node_labels", None) or None


def _exploration(name: str, sweep, experiment) -> ExplorationResult:
    """The exploration *sweep*, as recorded: the result itself, or its keywords, with the ``results`` themselves or the recording of each of its ``cells``, of which its ``observable`` names the one variable to keep."""
    if isinstance(sweep, ExplorationResult):
        return sweep
    if "cells" in sweep:
        cells = [simulation_result(cell, experiment).data for cell in sweep["cells"]]
        course = cells[0]
        if observed := sweep.get("observable"):
            held = course.coords["variable"].values.tolist()
            if observed not in held:
                raise ValueError(f"exploration {name!r} observes {observed!r}, and a run records {', '.join(held)} alone.")
            cells = [cell.sel(variable=[observed]) for cell in cells]
            course = cells[0]
        sweep = {key: value for key, value in sweep.items() if key != "cells"} | {
            "results": np.stack([cell.values for cell in cells]),
            "dims": course.dims,
            "times": course.time.values,
            "output_names": course.coords["variable"].values.tolist(),
            "nodes": course.indexes.get("node"),
        }
    axes = [Bunch(name=axis, explored_values=np.asarray(values), n=len(values)) for axis, values in sweep["axes"].items()]
    return ExplorationResult(**{**sweep, "name": name, "axes": axes})


def _observations(recorded: Mapping, experiment) -> dict:
    """Each recorded observation under the axes the experiment declares for it (`_known_observation_dims`)."""
    dims = _known_observation_dims(experiment) if recorded and experiment is not None else {}
    nodes = _node_labels(experiment)
    return {
        name: simulation_result(value, experiment)
        if isinstance(value, Mapping)
        else _observation_dataarray(value, dims.get(name), nodes, name=name)
        for name, value in recorded.items()
    }
