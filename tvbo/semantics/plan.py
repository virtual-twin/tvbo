"""The plan of an experiment: frozen, typed parts of derived values for one run, one part per concern.

`plan` builds it from the elaborated experiment (`elaborate`): the window, the solver, each coupling bound, the connectivity, the per-node values, the noise process, the delays, and the observations, events and continuations each run of the experiment carries. A plan is never authored and never serialised; it is what a backend translates. Every value is the shared answer the backends read today (`BaseAdapter.get_integration_info`, `coupling_bindings`, `node_parameter_arrays`, `SimulationExperiment.noise_sigma_array`, `SimulationExperiment.network_delays`), computed once. Expressions are parsed once, through `parse_eq`. Arrays are read-only views, so no reader of a plan can write through one into the arrays it was derived from.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Window:
    """The window a run integrates: ``transient`` time units of settling, then ``duration`` of measurement, ``step`` apart, and the same split in steps; ``n_transient`` is the index that cuts the two."""

    step: float
    duration: float
    transient: float
    n_transient: int
    n_measured: int

    @property
    def total(self) -> float:
        """The time a run integrates, settling included."""
        return self.transient + self.duration


@dataclass(frozen=True)
class Solver:
    """How a run steps: the integration method under its canonical name, and the coupling evaluation in effect, ``None`` where evaluating the coupling per stage and per step integrate the same system."""

    method: str
    coupling_evaluation: str | None


@dataclass(frozen=True)
class CouplingBinding:
    """One network coupling, bound to the model it couples.

    ``gathered`` are the states the rows of ``x_j`` hold, in that order, and ``local`` the states ``x_i`` and ``<state>_i`` read of the target node. ``pre`` and ``post`` are the pre- and post-expression parsed against the coupling's parameters, ``x_j``, ``x_i``, ``gx``, the gathered states by bare name and as ``<state>_j``, and the local states as ``<state>_i``; a pre-expression of several components parses to a tuple. ``parameters`` are the coupling's parameter values, and ``delayed`` whether it reads delayed states.
    """

    gathered: tuple[str, ...]
    local: tuple[str, ...]
    pre: Any
    post: Any
    parameters: Mapping[str, Any]
    delayed: bool


@dataclass(frozen=True)
class Connectivity:
    """The network a run integrates: its node count, the node labels in the order of its matrices, and its dense weight matrix, ``None`` where it carries none."""

    n_nodes: int
    labels: tuple[str, ...]
    weights: np.ndarray | None


@dataclass(frozen=True)
class NodeValues:
    """Per-node values: for each parameter of the model a declared node sets, one value per node in the order of the network's matrices, every other node holding the model's value."""

    parameters: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class NoiseProcess:
    """The noise a run draws: its standard deviation per state variable in model order, whether the run is stochastic, whether the noise is additive, and the seed it is drawn from, ``None`` where the record states none."""

    sigma: np.ndarray
    stochastic: bool
    additive: bool
    seed: int | None


@dataclass(frozen=True)
class Delays:
    """The delay of every connection on the integration's clock, ``None`` for a network without delays or one whose delays await a bound reference; the longest of them; and the history a run keeps, in steps."""

    time: np.ndarray | None
    longest: float
    horizon: int


@dataclass(frozen=True)
class Sampling:
    """One observation as a run records it: its sampling period, ``None`` where it records every step, the sources it reads and the steps of its pipeline in order, each the elaborated record's own step."""

    period: float | None
    source: tuple[str, ...]
    pipeline: tuple[Any, ...]


@dataclass(frozen=True)
class Trigger:
    """One event as a run applies it, lowered: its type, the state variable and node indices it targets, and the times it fires at."""

    event_type: str | None
    target_variable: str | None
    target_regions: tuple[int, ...]
    trigger_times: tuple[float, ...]


@dataclass(frozen=True)
class ContinuationSetup:
    """One continuation: the parameters it frees and holds, and the branches it follows."""

    free_parameters: tuple[str, ...]
    held_parameters: tuple[str, ...]
    branches: tuple[str, ...]


@dataclass(frozen=True)
class Plan:
    """The derived values of one run of an experiment, one part per concern; keyed parts are keyed as the experiment keys them."""

    window: Window
    solver: Solver
    couplings: Mapping[str, CouplingBinding]
    connectivity: Connectivity
    nodes: NodeValues
    noise: NoiseProcess
    delays: Delays
    observations: Mapping[str, Sampling]
    events: Mapping[str, Trigger]
    continuations: Mapping[str, ContinuationSetup]


def plan(experiment) -> Plan:
    """The plan of *experiment*, built from its elaborated record; *experiment* is left as it was.

    Raises:
        ValueError: The experiment does not elaborate (`elaborate`), or a coupling reads a state it does not transmit (`coupling_bindings`).
    """
    from tvbo.adapters.base import BaseAdapter, coupling_evaluation_in_effect
    from tvbo.semantics.elaborate import elaborate

    elaborated = elaborate(experiment)
    info = BaseAdapter(elaborated).get_integration_info()
    connectivity = _connectivity(elaborated)
    return Plan(
        window=Window(
            step=info["dt"],
            duration=info["duration"],
            transient=info["transient_time"],
            n_transient=info["n_transient"],
            n_measured=info["n_measured"],
        ),
        solver=Solver(
            method=info["method"],
            coupling_evaluation=coupling_evaluation_in_effect(elaborated.integration, connectivity.n_nodes),
        ),
        couplings=_frozen(_couplings(elaborated)),
        connectivity=connectivity,
        nodes=_node_values(elaborated),
        noise=_noise(elaborated),
        delays=_delays(elaborated),
        observations=_frozen(_observations(elaborated)),
        events=_frozen(_events(elaborated)),
        continuations=_frozen(_continuations(elaborated)),
    )


def _couplings(experiment) -> dict[str, CouplingBinding]:
    """Each network coupling of *experiment* bound to its model (`CouplingBinding`)."""
    from tvbo.parse.expression import parse_eq
    from tvbo.templates.base.utils import coupling_bindings
    from tvbo.utils import as_list, network_couplings

    bound = {}
    for key, coupling in network_couplings(experiment.network).items():
        bindings = coupling_bindings(experiment.dynamics, coupling)
        local = tuple(str(s) for s in as_list(coupling.local_states))
        parameters = {str(name): parameter.value for name, parameter in (coupling.parameters or {}).items()}
        names = [
            "x_j",
            "x_i",
            "gx",
            *(f"gx_{k}" for k in bindings["gx_indices"]),
            *bindings["cvar_names"],
            *(f"{state}_j" for state in bindings["cvar_names"]),
            *(f"{state}_i" for state in bindings["vec_states"]),
            *parameters,
        ]
        bound[str(key)] = CouplingBinding(
            gathered=tuple(bindings["cvar_names"]),
            local=local,
            pre=_parsed(parse_eq(coupling.pre_expression, parameters=names)),
            post=_parsed(parse_eq(coupling.post_expression, parameters=names)),
            parameters=_frozen(parameters),
            delayed=bool(coupling.delayed),
        )
    return bound


def _connectivity(experiment) -> Connectivity:
    """*experiment*'s network as a run integrates it (`Connectivity`)."""
    from tvbo.adapters.base import dense_matrix

    network = experiment.network
    return Connectivity(
        n_nodes=int(network.number_of_nodes or 1),
        labels=tuple(network.node_labels),
        weights=_read_only(dense_matrix(network, "weight")),
    )


def _node_values(experiment) -> NodeValues:
    """The per-node parameter values *experiment*'s declared nodes set (`node_parameter_arrays`)."""
    from tvbo.adapters.base import node_parameter_arrays

    dynamics = getattr(experiment, "dynamics", None)
    arrays = node_parameter_arrays(experiment.network, dynamics) if dynamics is not None else {}
    return NodeValues(parameters=_frozen({name: _read_only(values) for name, values in arrays.items()}))


def _noise(experiment) -> NoiseProcess:
    """The noise *experiment* draws (`SimulationExperiment.run_noise`, `SimulationExperiment.noise_sigma_array`)."""
    process = experiment.run_noise if getattr(experiment, "dynamics", None) is not None else None
    sigma = experiment.noise_sigma_array if getattr(experiment, "dynamics", None) is not None else np.zeros(0)
    seed = getattr(process, "seed", None)
    return NoiseProcess(
        sigma=_read_only(sigma),
        stochastic=process is not None,
        additive=bool(getattr(process, "additive", True)) if process is not None else True,
        seed=None if seed is None else int(seed),
    )


def _delays(experiment) -> Delays:
    """The delays *experiment* integrates (`SimulationExperiment.network_delays`)."""
    from tvbo.behaviour.network import NoDelays

    network = experiment.network
    time = None
    if not network.delays_await_binding():
        try:
            time = np.asarray(experiment.network_delays(), dtype=float)
        except NoDelays:
            time = None
    return Delays(time=_read_only(time), longest=experiment.max_delay, horizon=experiment.horizon)


def _observations(experiment) -> dict[str, Sampling]:
    """Each observation of *experiment* as a run records it (`Sampling`)."""
    from tvbo.utils import as_list, keyed_items

    sampled = {}
    for name, observation in keyed_items(getattr(experiment, "observations", None), "observations"):
        period = getattr(observation, "period", None)
        sampled[str(name)] = Sampling(
            period=None if period is None else float(period),
            source=tuple(str(s) for s in as_list(getattr(observation, "source", None))),
            pipeline=tuple(as_list(getattr(observation, "pipeline", None))),
        )
    return sampled


def _events(experiment) -> dict[str, Trigger]:
    """Each event of *experiment*, as `elaborate` lowers it (`Trigger`)."""
    from tvbo.utils import as_list, keyed_items

    triggers = {}
    for name, event in keyed_items(getattr(experiment, "events", None), "events"):
        event_type = getattr(event, "event_type", None)
        triggers[str(name)] = Trigger(
            event_type=None if event_type is None else str(getattr(event_type, "value", event_type)),
            target_variable=getattr(event, "target_variable", None),
            target_regions=tuple(int(r) for r in as_list(getattr(event, "target_regions", None))),
            trigger_times=tuple(float(t) for t in as_list(getattr(event, "trigger_times", None))),
        )
    return triggers


def _continuations(experiment) -> dict[str, ContinuationSetup]:
    """Each continuation of *experiment* (`ContinuationSetup`)."""
    from tvbo.utils import as_list, keyed_items

    def names(collection) -> tuple[str, ...]:
        if isinstance(collection, Mapping):
            return tuple(str(key) for key in collection)
        return tuple(str(getattr(member, "name", member)) for member in as_list(collection))

    return {
        str(name): ContinuationSetup(
            free_parameters=names(getattr(continuation, "free_parameters", None)),
            held_parameters=names(getattr(continuation, "held_parameters", None)),
            branches=names(getattr(continuation, "branches", None)),
        )
        for name, continuation in keyed_items(getattr(experiment, "continuations", None), "continuations")
    }


def _parsed(expression):
    """*expression* as a plan holds it: a list `parse_eq` returns for an expression of several components becomes a tuple."""
    return tuple(expression) if isinstance(expression, list) else expression


def _frozen(mapping: dict) -> Mapping:
    """A read-only view of *mapping*."""
    return MappingProxyType(dict(mapping))


def _read_only(array):
    """A read-only view of *array*, ``None`` for ``None``; the array itself stays writable for its owner."""
    if array is None:
        return None
    view = np.asarray(array).view()
    view.flags.writeable = False
    return view


__all__ = [
    "Connectivity",
    "ContinuationSetup",
    "CouplingBinding",
    "Delays",
    "NodeValues",
    "NoiseProcess",
    "Plan",
    "Sampling",
    "Solver",
    "Trigger",
    "Window",
    "plan",
]
