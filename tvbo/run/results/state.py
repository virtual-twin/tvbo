"""The state a JAX-style program starts from."""

from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from tvbo.run.results.timeseries import TimeSeries
from tvbo.specify.datamodel import Network
from tvbo.specify.pytree import Pytree, format_pytree_as_string


class SimulationState(Pytree):
    """Bundled state passed to the integration backends for one simulation.

    Groups everything a backend needs to advance a run: the initial conditions, the `Network`, the integration step, the noise configuration, model parameters, stimulus, monitor settings, and the number of time steps.
    Registered as a JAX pytree so it can flow through `jit`/`vmap`; `nt` is kept static while the remaining fields are dynamic children.

    Args:
        initial_conditions: Initial state as a `TimeSeries` (history buffer).
        network: The `Network` (connectivity and coupling) to simulate.
        dt: Integration time step.
        noise: Noise configuration, including per-state-variable sigma.
        parameters: Model parameter pytree.
        stimulus: Stimulus specification applied during integration.
        monitor_parameters: Settings controlling recorded outputs.
        nt: Number of integration steps to run.
    """

    def __init__(
        self,
        initial_conditions: TimeSeries,
        network: Network,
        dt,
        noise,
        parameters,
        stimulus,
        monitor_parameters,
        nt,
    ):
        self.initial_conditions = initial_conditions
        self.network = network
        self.dt = dt
        self.noise = noise
        self.parameters = parameters
        self.stimulus = stimulus
        self.monitor_parameters = monitor_parameters
        self.nt = nt

    LEAVES: ClassVar[tuple[str, ...]] = (
        "initial_conditions",
        "network",
        "dt",
        "noise",
        "parameters",
        "stimulus",
        "monitor_parameters",
    )
    STATIC: ClassVar[tuple[str, ...]] = ("nt",)
    """``nt`` stays static so it is concrete where it sizes a scan or an ``arange`` under `jit`/`vmap`; everything else, the noise included, may be traced or batched."""

    def __repr__(self):
        """Return a string representation of the SimulationState object.

        Shows all fields in the pytree structure.
        """
        return format_pytree_as_string(self, "SimulationState", "", False, False)

    # ---------------- Convenience: noise sigma helpers ----------------
    @property
    def n_state_variables(self) -> int:
        """Number of state variables inferred from the initial conditions."""
        try:
            # initial_conditions: (H, S, R, M) or (T, S, R, M)
            return int(self.initial_conditions.data.shape[1])
        except Exception:
            return 0

    @property
    def state_variable_names(self):
        """State-variable names, falling back to positional indices as strings.

        Returns the `"State Variable"` labels from the initial conditions when they are present and match the number of state variables, otherwise a list of stringified indices.
        """
        ld = getattr(self.initial_conditions, "labels_dimensions", {}) or {}
        names = ld.get("State Variable", None)
        if names is not None and len(names) == self.n_state_variables:
            return names
        return [str(i) for i in range(self.n_state_variables)]

    def _ensure_noise_holder(self):
        if getattr(self, "noise", None) is None:
            # Lightweight holder with default seed and sigma_vec
            class _N:  # noqa: N801 - internal simple holder
                def __init__(self):
                    self.seed = 0
                    self.sigma_vec = None

            self.noise = _N()
        if getattr(self.noise, "sigma_vec", None) is None:
            import jax.numpy as jnp

            self.noise.sigma_vec = jnp.zeros((self.n_state_variables,), dtype=jnp.asarray(self.dt).dtype)
        return self.noise

    def get_state_variable_index(self, name_or_index) -> int:
        """Resolve a state variable to its integer index.

        Args:
            name_or_index: A state-variable name or an integer index. Integers are returned unchanged; unknown names fall back to `0`.

        Returns:
            The integer index of the state variable.
        """
        if isinstance(name_or_index, int):
            return int(name_or_index)
        names = self.state_variable_names
        try:
            return int(names.index(str(name_or_index)))
        except Exception:
            return 0

    def set_sigma_for(self, name_or_index, value):
        """Set the noise sigma for one state variable (or all at once).

        Rebuilds `noise.sigma_vec` rather than mutating it in place, so it is safe to call before `jit`/`vmap`.

        Args:
            name_or_index: The state variable to target, by name or index.
            value: A scalar sigma for the selected variable, or a list/tuple giving sigma for every state variable at once.

        Returns:
            `self`, to allow method chaining.

        Raises:
            ValueError: If a list/tuple `value` does not match the number of state variables.
        """
        import jax.numpy as jnp

        idx = self.get_state_variable_index(name_or_index)
        noise = self._ensure_noise_holder()
        # Rebuild sigma_vec to avoid in-place mutation issues
        sv = jnp.zeros((self.n_state_variables,), dtype=jnp.asarray(self.dt).dtype)
        if isinstance(value, (list, tuple)):
            # Allow list to set all values directly
            arr = jnp.asarray(value, dtype=sv.dtype)
            if arr.shape[0] != sv.shape[0]:
                raise ValueError("Length of sigma list must match number of state variables")
            sv = arr
        else:
            sv = sv.at[idx].set(jnp.asarray(value, dtype=sv.dtype))
        noise.sigma_vec = sv
        return self

    def set_sigma_many(self, mapping: dict):
        """Set multiple sigma values using a dict: { 'V': 0.02, 'W': 0.0 }."""
        import jax.numpy as jnp

        noise = self._ensure_noise_holder()
        sv = jnp.zeros((self.n_state_variables,), dtype=jnp.asarray(self.dt).dtype)
        for k, v in (mapping or {}).items():
            idx = self.get_state_variable_index(k)
            sv = sv.at[idx].set(jnp.asarray(v, dtype=sv.dtype))
        noise.sigma_vec = sv
        return self

    class _NoiseSetter:
        def __init__(self, state, index):
            self._state = state
            self._index = int(index)

        @property
        def sigma(self):
            n = self._state._ensure_noise_holder()
            import numpy as _np

            sv = _np.asarray(n.sigma_vec) if getattr(n, "sigma_vec", None) is not None else None
            if sv is None:
                return 0.0
            return float(sv[self._index])

        @sigma.setter
        def sigma(self, value):
            self._state.set_sigma_for(self._index, value)

    class _StateVarProxy:
        def __init__(self, state, index):
            self._state = state
            self._index = int(index)
            self.noise = SimulationState._NoiseSetter(state, index)

    class _StateVariablesProxy:
        def __init__(self, state):
            self._state = state
            self._names = state.state_variable_names

        def __getattr__(self, name):
            idx = self._state.get_state_variable_index(name)
            return SimulationState._StateVarProxy(self._state, idx)

        def __getitem__(self, key):
            idx = self._state.get_state_variable_index(key)
            return SimulationState._StateVarProxy(self._state, idx)

    @property
    def state_variables(self):
        """Ergonomic proxy: state.state_variables.V.noise.sigma = 0.02.

        This updates state.noise.sigma_vec appropriately. Safe to use before jit/vmap.
        """
        return SimulationState._StateVariablesProxy(self)

    def convert_dtype(self, target_dtype=jnp.float32):
        """Convert the dtype of the parameter pytree.

        Useful for converting between 32 and 64 bit types.

        Parameters
        ----------
        pytree : pytree
            The parameter tree whose dtype needs to be converted.
        target_dtype : jnp.dtype, optional
            The target dtype to convert to. Defaults to jnp.float32.

        Returns:
        -------
        converted_pytree : pytree
            The parameter tree with converted dtype.

        Notes:
        -----
        This method recursively traverses the pytree structure and converts all leaf nodes to the specified target dtype.
        It preserves the overall structure of the pytree while changing the dtype of its elements.
        """

        def get_int_dtype(float_dtype):
            """Return the integer dtype paired with the given float dtype."""
            return jnp.int32 if float_dtype == jnp.float32 else jnp.int64

        int_dtype = get_int_dtype(target_dtype)

        def convert_leaf(x):
            """Cast a single pytree leaf to the target float or integer dtype."""
            if isinstance(x, (jax.Array, np.ndarray)):
                if np.issubdtype(x.dtype, np.integer):
                    return jnp.array(x, dtype=int_dtype)
                if np.issubdtype(x.dtype, np.inexact):
                    return jnp.array(x, dtype=target_dtype)
                return x
            elif isinstance(x, float):
                return jnp.array(x, dtype=target_dtype)
            elif isinstance(x, int):
                return x
            else:
                return x  # Keep other types unchanged

        return jax.tree_util.tree_map(convert_leaf, self)
