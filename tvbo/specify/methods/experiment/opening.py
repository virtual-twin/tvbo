"""What a run opens on: its state, its parameters, its noise and the delay window its history fills."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tvbo.specify.elaboration.connections import network_couplings
from tvbo.specify.elaboration.values import initial_value
from tvbo.specify.methods.experiment.written import _hoist_coupling_parameters, _stated_seed
from tvbo.specify.methods.network.delays import NoDelays
from tvbo.specify.methods.network.trials import drawing_from, realised_per_trial
from tvbo.specify.pytree import Bunch, traverse_metadata
from tvbo.specify.records import keyed_items
from tvbo.specify.units import time_unit_of

if TYPE_CHECKING:
    from tvbo.run.results.timeseries import TimeSeries


class Opening:
    """What a run opens on: its state, its parameters, its noise and the delay window its history fills."""

    def _node_varying(self, derived_parameters) -> set[str]:
        """The names of the model's parameters that take a value per node, by their declared layout (:func:`tvbo.specify.elaboration.optimization.layout`) or a node of the network setting them, and of every derived parameter among *derived_parameters* that reads one."""
        from tvbo.specify.elaboration.dims import N_NODES
        from tvbo.specify.elaboration.optimization import layout

        varying = {str(name) for name, p in (self.dynamics.parameters or {}).items() if layout(p)[:1] == (N_NODES,)}
        varying |= {
            str(name)
            for node in (getattr(self.network, "nodes", None) or [])
            for name in (getattr(node, "parameters", None) or {})
        }
        while reads := {str(eq.lhs) for eq in derived_parameters if {str(s) for s in eq.rhs.free_symbols} & varying} - varying:
            varying |= reads
        return varying

    @property
    def noise_sigma_array(self) -> np.ndarray:
        """Each state variable's noise amplitude, one entry per state variable in model order, as `tvbo.specify.elaboration.noise.noise_sigmas` reads it off the dynamics and the integration's noise.

        Raises:
            ValueError: The integration's noise targets a name that is not a state variable of the model.
        """
        from tvbo.specify.elaboration.noise import noise_sigmas

        return np.array(list(noise_sigmas(self.dynamics, getattr(self.integration, "noise", None)).values()))

    @property
    def noise_driven(self) -> dict[str, float]:
        """The state variables a noise drives, each keyed by name to its positive amplitude, in model order: the positive entries of `noise_sigma_array`.

        Raises:
            ValueError: The integration's noise targets a name that is not a state variable of the model.
        """
        from tvbo.specify.elaboration.noise import noise_sigmas

        sigmas = noise_sigmas(self.dynamics, getattr(self.integration, "noise", None))
        return {name: sigma for name, sigma in sigmas.items() if sigma > 0}

    @property
    def run_noise(self):
        """The noise process a run draws from, or ``None`` for a deterministic run.

        That on the state variables a noise drives (`tvbo.specify.elaboration.noise.noise_processes`), whose amplitudes may differ and whose process is one per run, and the integration's as declared where none is driven.

        Raises:
            NotImplementedError: The state variables are driven by processes of different kinds or correlation times.
        """
        from tvbo.specify.elaboration.noise import noise_processes

        declared = self.integration.noise
        processes = noise_processes(self.dynamics, declared)
        driving = [processes[name] for name in self.noise_driven]
        if len({(process.additive, process.correlation_time) for process in driving}) > 1:
            raise NotImplementedError(
                f"the state variables {', '.join(self.noise_driven)} are driven by noises of different kinds or correlation times, and a run draws one process. Declare one `additive` and one `ntau` for them."
            )
        return driving[0] if driving else declared

    def collect_state(self, initial_conditions: TimeSeries | None = None):
        """Assemble a `SimulationState` pytree for the JAX-style backends.

        Read from the elaborated experiment (`elaborate`), as the kernel it is passed to is rendered from it. Gathers the parameter collection (expanding coupling parameters with shape annotations, wrapping array-valued parameters as ndarrays so the JAX backend receives real arrays, and giving a parameter the declared nodes set a per-node column), the network with the weight and length matrices its kernel reads resident, integration step/step-count, and the noise wrapper into a single state object.

        Args:
            initial_conditions: History to seed the state with. When omitted, initial conditions are collected from the experiment via `collect_initial_conditions`.

        Returns:
            A `SimulationState` carrying initial conditions, network, `dt`, step count, noise, and parameters.
        """
        from tvbo.run.results.state import SimulationState

        experiment = self.elaborate()
        parameters = experiment.get_parameters_collection(
            keys_to_exclude=[
                "derived_parameters",
                "conduction_speed",
                "coupling_inputs",
            ]
        )
        # Wrap array-valued (per-mode) parameters as ndarrays so the JAX backend receives jnp arrays. Bare Python lists would survive convert_dtype's tree_map (which descends into the list and only converts the scalar elements, leaving a list[Array]) and then break `scalar * param` arithmetic in the generated dfun. Mirrors render_jax_default (tvboptim).
        experiment._arrayify_parameter_values(parameters)
        for name, values in experiment._node_parameter_arrays().items():
            parameters.dynamics[name] = values[:, None]  # a column over (node, mode), the state rows' layout

        network = experiment.network
        if network is not None:
            network = network.materialize(*(name for name in ("weight", "length") if network.carries(name)))
        state = SimulationState(
            initial_conditions=(
                initial_conditions if initial_conditions is not None else experiment.collect_initial_conditions()
            ),
            network=network,
            dt=experiment.integration.step_size,
            nt=int(np.ceil(experiment.integration.duration / experiment.integration.step_size)),
            noise=experiment.run_noise,
            parameters=parameters,
            stimulus=None,
            monitor_parameters=None,
        )
        # Attach state variable names for ergonomic noise setters
        try:
            state._svar_names = list(experiment.dynamics.state_variables.keys())
        except Exception:
            pass
        return state

    def _node_parameter_arrays(self) -> dict[str, np.ndarray]:
        """`tvbo.specify.elaboration.nodes.node_parameter_arrays` for this experiment's network and dynamics."""
        from tvbo.specify.elaboration.nodes import node_parameter_arrays

        return node_parameter_arrays(self.network, self.dynamics)

    def _arrayify_parameter_values(self, parameters: Bunch) -> None:
        """Convert list/tuple-valued parameters in the collection to ``np.array``.

        Array-valued constants (e.g. the Stefanescu-Jirsa per-mode coupling vectors/matrices) arrive as nested Python lists from the metadata. The JAX backend evaluates the dfun with these values as ``_p`` leaves, and ``scalar * list`` raises ``TypeError`` under JAX. Wrapping them as ndarrays makes ``SimulationState.convert_dtype`` emit real ``jnp`` arrays (an ndarray is a single pytree leaf, whereas a list is traversed element-wise). Recurses through the nested ``dynamics``/``coupling`` Bunches; scalars and existing arrays are left untouched.
        """
        from tvbo.specify.elaboration.values import is_array_valued

        def _walk(container):
            for key, value in list(container.items()):
                if isinstance(value, dict):
                    _walk(value)
                elif is_array_valued(value) and not isinstance(value, np.ndarray):
                    try:
                        container[key] = np.asarray(value)
                    except (TypeError, ValueError):
                        pass

        _walk(parameters)

    def _largest_n_trials(self) -> int:
        """The largest ``n_trials`` any exploration of this experiment runs, 1 when none runs more than one trial."""
        return max(
            (int(getattr(e, "n_trials", None) or 1) for _, e in keyed_items(self.explorations, "explorations")), default=1
        )

    def network_realisations(self) -> dict[str, np.ndarray | None] | None:
        """The weights and tract lengths of this experiment's network as realised for each trial of its largest ``n_trials`` ensemble (:meth:`tvbo.specify.datamodel.Network.trial_realisations`), which the run hands the generated module as ``network_realisations``; None when the network is built once per run or no exploration runs more than one trial. A network that keeps a random subset of its source's nodes draws it from ``execution.random_seed`` in every realisation, as its build did."""
        n_trials = self._largest_n_trials()
        if not realised_per_trial(self.network) or n_trials < 2:
            return None
        with drawing_from(_stated_seed(self.execution)):
            return self.network.trial_realisations(n_trials)

    def _delay_step(self) -> float | None:
        """This experiment's integration step, which a transform on the network's ``delay`` may name as ``dt`` (`Network.calculate_delays`), or ``None`` without an integration."""
        step = getattr(getattr(self, "integration", None), "step_size", None)
        return None if step is None else float(step)

    def _clock(self) -> str:
        """The time unit this experiment integrates in: the integration's, else the experiment's, else ms (`time_unit_of`)."""
        return time_unit_of(getattr(self, "integration", None), self)

    def network_delays(self):
        """The delay of every connection as this experiment integrates it: `Network.integrated_delays` with this experiment's integration step and clock.

        The one read behind the delay matrix a run hands its graph, the longest delay the history is sized by and the check that switches delayed logic off, so the three cannot disagree. Every network comes back on the integration's clock, whatever unit its source states.
        """
        return self.network.integrated_delays(self._delay_step(), self._clock())

    def derived_delay_clock_factor(self) -> float:
        """`Network.derived_delay_clock_factor` on this experiment's integration clock: what a backend that divides tract length by conduction speed in its own code scales by."""
        return self.network.derived_delay_clock_factor(self._clock())

    @property
    def max_delay(self) -> float:
        """The longest delay of the current network as this experiment integrates it (`network_delays`); zero for a network with no delays, and for one whose delays read a reference no run has bound yet (`Network.delays_await_binding`)."""
        if self.network is None or self.network.delays_await_binding():
            return 0.0
        try:
            delays = self.network_delays()
        except NoDelays:
            return 0.0
        # Use nanmax to ignore NaN values for non-existent edges
        max_val = np.nanmax(delays)
        return float(max_val) if not np.isnan(max_val) else 0.0

    @property
    def horizon(self, dt: float | None = None) -> int:
        """Number of history steps needed given delays and dt, like the old `horizon` attribute."""
        if dt is None:
            dt = float(self.integration.step_size)
        md = self.max_delay
        return int(round(md / dt)) + 1 if dt > 0 else 1

    def opening_state(self) -> np.ndarray:
        """The declared state a run opens on, by state variable, node and mode.

        A state variable that declares a `distribution` is sampled per node from the seed `resolve_distribution` gives it, its own or the run's (`run_seed`); every other one is seeded from its scalar `initial_value`. A node's own declared state (``nodes: [{state: {theta: {value: 0.8}}}]``) overrides either, through the reader the tvboptim backend uses.
        """
        from tvbo.specify.elaboration.nodes import node_initial_states
        from tvbo.specify.elaboration.values import run_seed

        n_modes = getattr(self.dynamics, "number_of_modes", 1) or 1
        n_nodes = getattr(self.network, "number_of_nodes", None) or 1
        variables = self.dynamics.state_variables.values()
        if any(getattr(sv, "distribution", None) for sv in variables):
            state = self.dynamics.get_initial_values(N=n_nodes, seed=run_seed(self))
        else:
            state = np.vstack([np.repeat(initial_value(sv), n_nodes).astype(float) for sv in variables])
        state = node_initial_states(self.network, self.dynamics, state)
        return np.repeat(state[:, :, None], repeats=n_modes, axis=2)

    def collect_initial_conditions(self):
        """Build the initial-history `TimeSeries` for the simulation: `opening_state` held over the delay window.

        Returns:
            A `TimeSeries` whose time axis is the history window `[-max_delay, 0]` and whose data, of shape `(horizon, n_state_vars, n_nodes, n_modes)`, is the opening state at every step.
        """
        from tvbo.run.results.timeseries import TimeSeries

        steps = self.horizon
        return TimeSeries(np.linspace(-self.max_delay, 0, steps), np.repeat(self.opening_state()[None], repeats=steps, axis=0))

    def get_parameters_collection(self, **kwargs):
        """Collect all experiment parameters into a nested `Bunch`.

        Traverses the experiment metadata, gathering parameters from the dynamics, coupling, network, and integration into a single container keyed by component.

        Args:
            **kwargs: Traversal options. `keys_to_exclude` is a list of keys to skip; `connectivity` and `coupling_inputs` are always excluded when any exclusions are given.

        Returns:
            A `Bunch` mapping component names to their parameter values.
        """
        if keys_to_exclude := kwargs.get("keys_to_exclude", []):
            keys_to_exclude = keys_to_exclude + ["connectivity", "coupling_inputs"]
        parameters = Bunch()
        traverse_metadata(
            self,
            callback_kwargs={"parameters": parameters},
            keys_to_exclude=keys_to_exclude,
        )
        _hoist_coupling_parameters(parameters, len(network_couplings(self.network)))
        return parameters

    @property
    def parameters(self):
        """The full collection of experiment parameters as a nested `Bunch`."""
        return self.get_parameters_collection()
