"""What a fit leaves: the parameters it found, its loss over the steps, and the posterior of an inference."""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from tvbo.run.results.extras import Extras
from tvbo.run.results.observations import unwrap_observation
from tvbo.run.results.simulation import SimulationResult
from tvbo.specify.pytree import Bunch


def jax_array(value):
    """*value* unwrapped to its array when it implements the JAX array protocol, else *value* itself.

    tvboptim's ``Parameter``/``BoundedParameter`` expose their value only through ``__jax_array__``: their ``__array__`` takes no ``dtype``, so ``np.asarray(p, dtype=float)`` raises and a fitted parameter would be dropped as non-numeric rather than saved.
    """
    unwrap = getattr(value, "__jax_array__", None)
    return unwrap() if unwrap is not None else value


def _loss_series(saved):
    """*saved* as the flat float array :attr:`OptimizationResult.loss_trajectory` promises.

    tvboptim records the loss into a pandas DataFrame, so the column arrives as an object Series of 0-d device scalars. That indexes by LABEL, which makes ``[-1]`` a ``KeyError`` rather than the last step, and reaches the container as nothing numeric. Anything that cannot be read as numbers yields None, so an optimization with no usable record reports none rather than a broken one.
    """
    try:
        a = np.asarray(getattr(saved, "values", saved), dtype=float)
    except (ValueError, TypeError):
        return None
    return a if a.ndim else a.reshape(1)


class OptimizationResult(Extras):
    """Result of gradient-based optimization.

    Provides structured access to optimization outputs including loss trajectory, parameter evolution, and final simulation.

    Attributes:
    ----------
    name : str
        Optimization/loss function name
    state : Bunch
        Final optimized state (alias: fitted_params)
    history : Bunch
        Per-step tracking: loss values, states, gradients
    simulation : SimulationResult
        Post-optimization simulation with attached observations
    loss_trajectory : jnp.ndarray
        Loss values at each step (convenience accessor)
    n_steps : int
        Number of optimization steps
    final_loss : float
        Final loss value
    hyperparameters : Bunch
        Optimizer settings (learning_rate, algorithm, etc.)
    """

    def __init__(
        self,
        name: str = None,
        state=None,
        history=None,
        simulation=None,
        n_steps: int = None,
        hyperparameters=None,
        **kwargs,
    ):
        self.name = name
        self.state = state
        self.fitted_params = state  # Legacy alias
        self.history = history or Bunch()
        self.fitting_data = history  # Legacy alias

        # Wrap simulation in SimulationResult if needed
        if simulation is not None and not isinstance(simulation, SimulationResult):
            self.simulation = SimulationResult(result=simulation)
        else:
            self.simulation = simulation

        self.n_steps = n_steps
        self.hyperparameters = hyperparameters or Bunch()
        self._extras = kwargs

        # Extract loss trajectory from history
        self._extract_metrics()

    def _extract_metrics(self):
        """Extract convenience metrics from history.

        The history is keyed, not attributed: tvboptim's callbacks write into a plain ``dict``, so ``"loss" in history`` is what finds the loss and ``history.loss`` finds nothing. Reading it by attribute left ``loss_trajectory`` and ``final_loss`` None for every gradient fit, which is why neither reached the container — the sibling ``parameters`` branch below was already keyed and did work.

        Every metric is assigned on every path, including the one where a recorded loss cannot be read as numbers: an attribute left unset is not None here but an ``AttributeError`` from ``__getattr__``, which ``__repr__`` then raises on.
        """
        self.loss_trajectory = None
        self.final_loss = self.initial_loss = self.loss_improvement = None
        if self.history and "loss" in self.history:
            loss_data = self.history["loss"]
            saved = next((v for v in (getattr(loss_data, a, None) for a in ("save", "array")) if v is not None), loss_data)
            self.loss_trajectory = _loss_series(saved)

            if self.loss_trajectory is not None and len(self.loss_trajectory) > 0:
                self.final_loss = float(self.loss_trajectory[-1])
                self.initial_loss = float(self.loss_trajectory[0])
                self.loss_improvement = self.initial_loss - self.final_loss

        # The optimizer step of every saved record, which tvboptim's saving callbacks write beside the loss and a multi-start run records for all its fits.
        starts = self._extras.get("starts")
        recorded = starts if starts is not None else self.history.get("loss") if self.history else None
        try:
            self.steps = np.asarray(recorded["step"], dtype=int)
        except (KeyError, IndexError, TypeError, ValueError):
            self.steps = None

        # Wall-clock seconds at the saved steps (WallTimeCallback, or a multi-start run's shared clock), and the step a wall-time budget stopped the fit at.
        self.wall_time = None
        if self.history and "wall_time" in self.history:
            timed = self.history["wall_time"]
            self.wall_time = _loss_series(getattr(timed, "save", timed))
        stopped = self.history.get("stopped_at") if self.history else None
        self.stopped_at = int(stopped) if stopped is not None else None

        # State trajectory (from SavingParametersCallback)
        if self.history and "parameters" in self.history:
            params_data = self.history["parameters"]
            if hasattr(params_data, "save"):
                traj = params_data.save
                if hasattr(traj, "tolist"):
                    self.state_trajectory = traj.tolist()
                else:
                    self.state_trajectory = list(traj) if hasattr(traj, "__iter__") else traj
            else:
                self.state_trajectory = params_data
        else:
            self.state_trajectory = None

    def __repr__(self):
        loss_str = f", final_loss={self.final_loss:.4f}" if self.final_loss is not None else ""
        return f"OptimizationResult(name='{self.name}', n_steps={self.n_steps}{loss_str})"

    # Plotting

    def plot(self, type="summary", ax=None, figsize=None, **kwargs):
        """Plot optimization results.

        Args:
            type: ``'summary'`` (default), the loss curve and the parameter trajectories; ``'loss'``, the loss curve only; ``'parameters'``, the free parameters over the steps; ``'state'``, the final fitted parameter values as bar charts.
            ax: Target axes, for the one plot that fits on one set of axes, ``type='loss'``.
            figsize: Size of the figure the plot makes itself.
            **kwargs: Forwarded to the matplotlib plot calls.

        Raises:
            ValueError: Axes are given to a plot of several panels, which makes its own figure.
        """
        from tvbo.report.plot.utils import use_tvbo_style

        if ax is not None and type != "loss":
            raise ValueError(
                f"The {type!r} plot of an optimization has several panels and draws its own figure; only 'loss' is drawn into given axes."
            )
        if ax is None:
            use_tvbo_style()
        if type == "loss":
            return self._plot_loss(ax=ax, figsize=figsize, **kwargs)
        if type == "parameters":
            return self._plot_parameters(figsize=figsize, **kwargs)
        if type == "state":
            return self._plot_state(figsize=figsize, **kwargs)
        # Default: summary
        return self._plot_summary(figsize=figsize, **kwargs)

    # --- loss curve ---------------------------------------------------

    def _get_loss_values(self):
        """Return loss trajectory as a numpy array, or None."""
        if self.loss_trajectory is not None:
            return np.asarray(self.loss_trajectory)
        # Fallback: try dict-style access on history (plain dict)
        if isinstance(self.history, dict) and "loss" in self.history:
            loss_data = self.history["loss"]
            if hasattr(loss_data, "save"):
                return np.asarray(loss_data["save"])
        return None

    def _plot_loss(self, ax=None, figsize=None, **kwargs):
        loss = self._get_loss_values()
        if loss is None:
            raise ValueError("No loss trajectory available")
        given = ax is not None
        if not given:
            ax = plt.subplots(figsize=figsize or (8, 3))[1]
        fig = ax.get_figure()
        ax.plot(np.arange(len(loss)), loss, **kwargs)
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_title(self.name or "Loss")
        if not given:
            fig.tight_layout()
            plt.close(fig)
        return fig

    # --- parameter trajectories ---------------------------------------

    @staticmethod
    def _flatten_params(state, prefix=""):
        """Flatten a (possibly nested) state to ``{dotted_name: ndarray}``.

        Recurses into containers (dicts, objects) and returns array-like values as leaves. A leaf is anything exposing ``ndim`` — numpy and jax alike; a jax array carries an empty ``__dict__``, so it is detected as a leaf here rather than recursed into as an empty container.
        """
        flat = {}
        if state is None:
            return flat
        # Treat JAX-array-protocol objects (e.g. tvboptim Parameter, BoundedParameter) as leaf nodes — don't recurse into their internal attrs like .low / .high.
        if hasattr(state, "__jax_array__"):
            try:
                arr = np.asarray(jax_array(state))
                if arr.dtype.kind in ("f", "i", "u"):
                    flat[prefix] = arr
            except (TypeError, ValueError):
                pass
            return flat
        items = None
        if isinstance(state, dict):
            items = state.items()
        elif hasattr(state, "__dict__") and not hasattr(state, "ndim"):
            items = ((k, v) for k, v in vars(state).items() if not k.startswith("_"))
        if items is not None:
            for k, v in items:
                name = f"{prefix}.{k}" if prefix else k
                sub = OptimizationResult._flatten_params(v, name)
                if sub:
                    flat.update(sub)
        else:
            # Leaf node
            try:
                arr = np.asarray(jax_array(state))
                if arr.dtype.kind in ("f", "i", "u"):
                    flat[prefix] = arr
            except (TypeError, ValueError):
                pass
        return flat

    def _get_param_trajectories(self):
        """Return ``{name: array(n_steps, ...)}`` from *state_trajectory*."""
        if not self.state_trajectory:
            return {}
        all_flat = [self._flatten_params(s) for s in self.state_trajectory]
        if not all_flat or not all_flat[0]:
            return {}
        names = list(all_flat[0].keys())
        result = {}
        for name in names:
            try:
                vals = [f[name] for f in all_flat if name in f]
                if len(vals) != len(all_flat):
                    continue
                result[name] = np.stack(vals)
            except (ValueError, KeyError):
                continue
        return result

    def observe_iterates(self, observe, names, batch_size=None):
        """Store the named observations at every saved iterate as ``trajectory_observations``, each stacked along the step axis.

        The parameter callback saves only the differentiable part of the state, so each iterate is recombined with the static part of the fitted state before ``observe`` maps it to its observations: every iterate is simulated as the fit saw it, with only the free parameters moved. The iterates are stacked into one batch and mapped by ``jax.lax.map``, *batch_size* of them vectorized at a time (``None``: one at a time), so ``observe`` must trace and the batch is compiled once.

        Raises:
            ValueError: If the fit saved no iterate.
        """
        from tvboptim.types.stateutils import combine_state, partition_state

        if not self.state_trajectory:
            raise ValueError(
                f"optimization {self.name!r} saved no parameter iterate, so its trajectory_observations have nothing to observe."
            )
        static = partition_state(self.state)[1]
        iterates = jax.tree.map(lambda *leaves: jnp.stack(leaves), *self.state_trajectory)
        observed = jax.lax.map(
            lambda diff: {name: unwrap_observation(observe(combine_state(diff, static))[name]) for name in names},
            iterates,
            batch_size=batch_size,
        )
        self._extras["trajectory_observations"] = {name: np.asarray(observed[name], dtype=float) for name in names}

    def _plot_parameters(self, figsize=None, **kwargs):
        trajectories = self._get_param_trajectories()
        if not trajectories:
            raise ValueError("No parameter trajectories available")
        n = len(trajectories)
        fig, axes = plt.subplots(
            n,
            1,
            figsize=figsize or (8, 2.5 * n),
            sharex=True,
            squeeze=False,
        )
        axes = axes[:, 0]
        for ax, (name, values) in zip(axes, trajectories.items(), strict=True):
            steps = np.arange(values.shape[0])
            if values.ndim == 1 or (values.ndim == 2 and values.shape[1] == 1):
                ax.plot(steps, values.ravel(), **kwargs)
            else:
                for j in range(values.shape[1]):
                    ax.plot(steps, values[:, j], alpha=0.4, linewidth=0.8, **kwargs)
            ax.set_ylabel(name)
        axes[-1].set_xlabel("Step")
        fig.suptitle(
            f"{self.name}: Parameters" if self.name else "Parameter Evolution",
        )
        fig.tight_layout()
        plt.close(fig)
        return fig

    # --- final state bar charts ---------------------------------------

    def _get_final_params(self):
        if self.state is None:
            return {}
        return self._flatten_params(self.state)

    def _plot_state(self, figsize=None, **kwargs):
        params = self._get_final_params()
        if not params:
            raise ValueError("No fitted parameters available")
        scalar = {k: float(v) for k, v in params.items() if v.ndim == 0}
        arrays = {k: v for k, v in params.items() if v.ndim > 0}
        n_panels = (1 if scalar else 0) + len(arrays)
        if n_panels == 0:
            raise ValueError("No parameters to plot")
        fig, axes = plt.subplots(
            1,
            n_panels,
            figsize=figsize or (4 * n_panels, 4),
            squeeze=False,
        )
        axes = axes[0]
        idx = 0
        if scalar:
            axes[idx].bar(list(scalar.keys()), list(scalar.values()), **kwargs)
            axes[idx].set_title("Scalar parameters")
            axes[idx].tick_params(axis="x", rotation=45)
            idx += 1
        for name, val in arrays.items():
            axes[idx].bar(np.arange(len(val)), val, **kwargs)
            axes[idx].set_xlabel("Node")
            axes[idx].set_title(name)
            idx += 1
        fig.suptitle(
            f"{self.name}: Fitted State" if self.name else "Fitted State",
        )
        fig.tight_layout()
        plt.close(fig)
        return fig

    # --- summary (loss + params) --------------------------------------

    def _plot_summary(self, figsize=None, **kwargs):
        loss = self._get_loss_values()
        trajectories = self._get_param_trajectories()
        n_panels = (1 if loss is not None else 0) + len(trajectories)
        if n_panels == 0:
            raise ValueError("No optimization data to plot")
        fig, axes = plt.subplots(
            n_panels,
            1,
            figsize=figsize or (8, 2.5 * n_panels),
            sharex=True,
            squeeze=False,
        )
        axes = axes[:, 0]
        idx = 0
        if loss is not None:
            steps = np.arange(len(loss))
            axes[idx].plot(steps, loss)
            axes[idx].set_ylabel("Loss")
            idx += 1
        for name, values in trajectories.items():
            steps = np.arange(values.shape[0])
            if values.ndim == 1 or (values.ndim == 2 and values.shape[1] == 1):
                axes[idx].plot(steps, values.ravel())
            else:
                for j in range(values.shape[1]):
                    axes[idx].plot(
                        steps,
                        values[:, j],
                        alpha=0.4,
                        linewidth=0.8,
                    )
            axes[idx].set_ylabel(name)
            idx += 1
        axes[-1].set_xlabel("Step")
        title = self.name or "Optimization"
        if self.final_loss is not None:
            title += f"  (final loss: {self.final_loss:.4f})"
        fig.suptitle(title)
        fig.tight_layout()
        plt.close(fig)
        return fig


class InferenceResult(Extras):
    """Result of Bayesian inference (posterior over parameters).

    Attributes:
    ----------
    name : str
        Inference name (the ``inferences:`` key).
    posterior : dict
        Posterior samples keyed by parameter dotted-name (the ``priors`` keys), each an array of length ``num_samples`` (× ``num_chains``).
    diagnostics : dict
        Sampler diagnostics (per-parameter ``mean``/``std``/``r_hat``/``n_eff`` etc., as returned by ``numpyro.diagnostics.summary``).
    weights : array or None
        Normalised weight of each draw, None where the draws count equally.
    distance : array or None
        Distance to the data of each draw of a likelihood-free sampler.
    history : dict
        What a sampler that works in generations recorded per generation, keyed by quantity.
    """

    def __init__(self, name=None, posterior=None, diagnostics=None, weights=None, distance=None, history=None, **kwargs):
        self.name = name
        self.posterior = posterior or {}
        self.diagnostics = diagnostics or {}
        self.weights = weights
        self.distance = distance
        self.history = history or {}
        self._extras = kwargs

    def mean(self):
        """Posterior mean per parameter, weighted where the draws carry weights."""
        return {k: float(np.average(np.asarray(v), weights=self.weights)) for k, v in self.posterior.items()}

    def std(self):
        """Posterior standard deviation per parameter, weighted where the draws carry weights."""
        mean = self.mean()
        return {
            k: float(np.average((np.asarray(v) - mean[k]) ** 2, weights=self.weights) ** 0.5)
            for k, v in self.posterior.items()
        }

    def __repr__(self):
        return f"InferenceResult(name={self.name!r}, params={list(self.posterior)})"
