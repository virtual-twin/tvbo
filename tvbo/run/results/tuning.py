"""What a tuning algorithm leaves: its history and the parameters it settled on."""

import numpy as np

from tvbo.run.results.extras import Extras
from tvbo.run.results.simulation import SimulationResult
from tvbo.specify.elaboration.optimization import HISTORY_TRACKS
from tvbo.specify.pytree import Bunch
from tvbo.specify.records import as_list, keyed_items


def _first_finite_record(records) -> int:
    """Index of the first record, along the leading axis, whose entries are all finite; zero where fewer than two records are, or where the records are not numbers."""
    try:
        finite = np.isfinite(np.asarray(records, dtype=float))
    except (TypeError, ValueError):
        return 0
    finite = finite.reshape(finite.shape[0], -1).all(axis=1)
    return int(np.argmax(finite)) if int(finite.sum()) >= 2 else 0


class AlgorithmResult(Extras):
    """Result of an iterative algorithm (FIC, EIB, etc.).

    Provides structured access to algorithm outputs with consistent naming regardless of which algorithm was run.

    Attributes:
    ----------
    name : str
        Algorithm name
    state : Bunch
        Final state with tuned parameters
    history : Bunch
        Per-iteration tracking: parameters, observations, metrics
    pre_tuning : SimulationResult
        Simulation BEFORE algorithm (for comparison)
    post_tuning : SimulationResult
        Simulation AFTER algorithm with attached observations
    n_iterations : int
        Number of iterations run
    hyperparameters : Bunch
        Algorithm hyperparameters used (eta, window_size, etc.)
    convergence : Bunch
        Convergence metrics (final values, deltas, etc.)
    last_window : Bunch
        Each observation the loop computes over a sliding window, over the window its last iteration read. Absent for an algorithm that has none.
    """

    def __init__(
        self,
        name: str = None,
        state=None,
        history=None,
        pre_tuning=None,
        post_tuning=None,
        post_tuning_observations=None,
        n_iterations: int = None,
        hyperparameters=None,
        state_names=None,
        **kwargs,
    ):
        self.name = name
        self.state = state
        self.history = history or Bunch()

        # Wrap simulations in SimulationResult for consistent access
        if pre_tuning is not None and not isinstance(pre_tuning, SimulationResult):
            self.pre_tuning = SimulationResult(result=pre_tuning, state_names=state_names)
        else:
            self.pre_tuning = pre_tuning

        if post_tuning is not None and not isinstance(post_tuning, SimulationResult):
            self.post_tuning = SimulationResult(
                result=post_tuning,
                observations=post_tuning_observations or Bunch(),
                state_names=state_names,
            )
        elif post_tuning is None and post_tuning_observations:
            # Streaming post-eval yields observations without a trajectory; expose them.
            self.post_tuning = SimulationResult(data=None, observations=post_tuning_observations)
        else:
            self.post_tuning = post_tuning

        self.n_iterations = n_iterations
        self.hyperparameters = hyperparameters or Bunch()
        self._extras = kwargs

        # Compute convergence metrics from history
        self.convergence = self._compute_convergence()

    def _compute_convergence(self):
        """Convergence metrics from history: for every recorded quantity, the history's own tracks (:data:`HISTORY_TRACKS`) aside, its last record as `<quantity>_final` and, with more than one record, `<quantity>_delta`.

        The delta is the last record minus the first finite one. A record that is not a number says the quantity was not defined yet, as a windowed quantity is before its first full window under `window_fill: in_stage`, so the delta spans the stretch over which the quantity is defined. With fewer than two finite records it is not a number, and so is a final record taken before the quantity was defined.
        """
        conv = Bunch()
        if self.history:
            for key, vals in self.history.items():
                if key not in HISTORY_TRACKS and hasattr(vals, "__len__") and len(vals) > 0:
                    conv[f"{key}_final"] = vals[-1] if hasattr(vals, "__getitem__") else vals
                    if len(vals) > 1:
                        conv[f"{key}_delta"] = vals[-1] - vals[_first_finite_record(vals)]
        return conv

    def join_stages(self, stages: list) -> None:
        """Hold the records of every stage in *stages* in place of the last stage's, as `Algorithm.history: all_stages` declares.

        *stages* are the stages the run reached, in their declared order, each with the `history`, the `n_iterations` and, where the algorithm declares `save_every`, the `iterations` its run returned; the last of them is this result's own. Every track is joined along its records in stage order, the track `stage` names the stage of each record, counted from 0, and the iteration numbers count on across the stages, each stage's after the iterations of the stages before it as `selected_iteration` counts, so every record has a label of its own. `n_iterations` becomes the sum over the stages, and the convergence is computed again over the joined history.
        """
        counts = [len(next(iter(stage.history.values()), ())) for stage in stages]
        self.history = Bunch(
            {track: np.concatenate([np.asarray(stage.history[track]) for stage in stages]) for track in self.history}
        )
        if self.history:
            self.history["stage"] = np.repeat(np.arange(len(stages)), counts)
        if self._extras.get("iterations") is not None:
            starts = np.cumsum([0, *(int(stage.n_iterations) for stage in stages[:-1])])
            self._extras["iterations"] = np.concatenate(
                [np.asarray(stage.iterations) + start for stage, start in zip(stages, starts, strict=True)]
            )
        self.n_iterations = sum(int(stage.n_iterations) for stage in stages)
        self.convergence = self._compute_convergence()

    def get(self, key, default=None):
        """Dict-like get for backward compat with Bunch-based code."""
        try:
            return getattr(self, key)
        except AttributeError:
            return default

    def __repr__(self):
        n_iter = self.n_iterations or (len(next(iter(self.history.values()))) if self.history else 0)
        return f"AlgorithmResult(name='{self.name}', n_iterations={n_iter})"


def algo_tuned_params(source) -> dict:
    """Map each algorithm name to the set of parameters it FITS.

    A parameter counts as fit by an algorithm when an ``update_rule`` targets it — the algorithm's own rules or, recursively, those of an algorithm it ``includes``. Lets ``estimate__<param>`` be sourced from the algorithm that actually tunes a parameter rather than one that merely carries it at its initial value (e.g. a FIC pre-pass that holds ``wLRE``/``wFFI`` fixed must not shadow the EIB pass that fits them). Empty dict when *source* exposes no introspectable algorithms; each present algorithm maps to a (possibly empty) set.
    """
    algos = getattr(source, "algorithms", None)
    if not algos:
        return {}
    by_name = dict(keyed_items(algos, "algorithms"))

    def _targets(algo):
        out = set()
        for rule in as_list(getattr(algo, "update_rules", None)):
            tp = getattr(rule, "target_parameter", None)
            nm = getattr(tp, "name", None) or (str(tp) if tp is not None else None)
            if nm:
                out.add(str(nm))
        return out

    def _tuned(name, seen):
        algo = by_name.get(name)
        if algo is None or name in seen:
            return set()
        seen.add(name)
        out = _targets(algo)
        for inc in as_list(getattr(algo, "includes", None)):
            inc_name = getattr(inc, "algorithm", None)
            inc_name = getattr(inc_name, "name", None) or inc_name
            if inc_name:
                out |= _tuned(str(inc_name), seen)
        return out

    return {name: _tuned(name, set()) for name in by_name}


def last_window_attrs(name, algo) -> dict:
    """What a ``last_window__`` variable of algorithm *name* states about itself in the container.

    ``iteration`` is ``"last"``: the window is the one the last iteration of the last stage read. A selection restores the tuned parameters and the settled state of its best iterate and leaves the window buffer where the loop ended, so under one the ``estimate__`` values and the evaluation beside the window are the restored iteration's, which need not be the window's. ``selected_iteration`` then names that iteration as the algorithm's own ``selected_iteration`` variable counts it (its last entry under ``scope: stage``; -1 where no iteration was eligible and the last one was kept), and ``description`` says the same in words.
    """
    attrs = {"iteration": "last"}
    selected = getattr(algo, "_extras", {}).get("selected_iteration")
    if selected is not None:
        attrs["selected_iteration"] = int(np.asarray(selected).reshape(-1)[-1])
        attrs["description"] = (
            f"The window the last iteration read, with tuning still running. The tuned values (estimate__*) and the evaluation after tuning (the algorithm__{name}__<observation> variables) are those of the iteration the selection restored: selected_iteration, counted as algorithm__{name}__selected_iteration counts it, and -1 where no iteration was eligible and the last one was kept."
        )
    return attrs
