# Copyright Berlin Institute of Health / Charité University Medicine Berlin Department of Neurology and Experimental Neurology Brain Simulation Section

"""Population Monte Carlo for generated tvboptim scripts (`Inference.sampler: population_monte_carlo`).

Approximate Bayesian computation: a parameter vector is kept when the model run at it lies closer to the data than a threshold, so no likelihood and no gradient is needed. A population of kept vectors is moved through generations of falling thresholds, each vector weighted by how much likelier the prior makes it than the proposals that could have produced it (Beaumont et al. 2009, doi 10.1093/biomet/asp052).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist

logger = logging.getLogger("tvbo.run")

_VARIANCE_FLOOR = 1e-10
"""Lowest variance the proposal keeps along a direction of the standardised parameters, relative to its widest, so a population lying on a line still has a proposal density."""


def _proposal_factor(particles: np.ndarray, weights: np.ndarray, kernel_scale: float) -> np.ndarray:
    """A matrix *L* with ``L @ L.T`` the proposal covariance: *kernel_scale* times the unbiased weighted covariance of *particles*, floored by `_VARIANCE_FLOOR`."""
    centred = particles - weights @ particles
    covariance = kernel_scale * (centred * weights[:, None]).T @ centred / (1.0 - np.sum(weights**2))
    scale = np.sqrt(np.diag(covariance))
    variances, directions = np.linalg.eigh(covariance / np.outer(scale, scale))
    return scale[:, None] * directions * np.sqrt(np.maximum(variances, _VARIANCE_FLOOR * variances.max()))


def _importance_weights(
    log_prior: np.ndarray, particles: np.ndarray, previous: np.ndarray, weights: np.ndarray, factor: np.ndarray
):
    """Normalised weights of *particles*: the prior density over the density of the mixture of proposals around the *previous* population."""
    whitened, whitened_previous = (np.linalg.solve(factor, x.T).T for x in (particles, previous))
    with np.errstate(divide="ignore"):
        log_previous = np.log(weights)
    squared = cdist(whitened, whitened_previous, "sqeuclidean")
    log_weights = log_prior - np.logaddexp.reduce(log_previous - 0.5 * squared, axis=1)
    unnormalised = np.exp(log_weights - log_weights.max())
    return unnormalised / unnormalised.sum()


def population_monte_carlo(
    distance: Callable[[Any, Any], Any],
    priors: dict[str, Any],
    *,
    num_samples: int,
    seed: int,
    initial_threshold: float = np.inf,
    threshold_quantile: float = 0.5,
    kernel_scale: float = 2.0,
    max_generations: int = 20,
    min_acceptance_rate: float = 0.01,
    n_parallel: Any = "auto",
) -> dict[str, Any]:
    """A weighted sample of the parameters whose *distance* to the data lies under a falling threshold.

    The first generation draws from *priors* and keeps the first *num_samples* proposals whose distance is below *initial_threshold*. Every later one picks a particle of the previous generation by its weight, moves it by a normal step whose covariance is *kernel_scale* times the weighted covariance of that generation, and keeps what lies in the priors' support and below the threshold, which is the lower of the previous threshold and the *threshold_quantile* of the previous generation's distances. A distance that is not finite is a rejection. The run ends after *max_generations*, or when a generation would need more than ``num_samples / min_acceptance_rate`` proposals; that generation is dropped and the one before it is the result.

    Proposal *k* of a generation draws from a key of its own and proposals are kept in their order, so the result does not depend on how many are evaluated at once.

    Args:
        distance: Maps a parameter vector, in the order of *priors*, and a random key to a scalar. The key is for the noise of a stochastic model.
        priors: One scalar numpyro distribution per parameter name.
        num_samples: Particles per generation.
        seed: Seed of every draw.
        initial_threshold: Threshold of the first generation; infinite keeps every finite distance.
        threshold_quantile: Quantile of a generation's distances that becomes the next threshold.
        kernel_scale: Factor on the weighted covariance.
        max_generations: Most generations to run.
        min_acceptance_rate: Kept over proposed below which a generation is given up.
        n_parallel: Proposals evaluated at once over all devices, or ``auto``.

    Returns:
        ``posterior`` (name → one value per particle), ``weights`` and ``distance`` (one per particle), and ``history``: ``threshold``, ``acceptance_rate``, ``evaluations`` and ``effective_sample_size``, one per generation.

    Raises:
        ValueError: If a setting is out of its range, a prior is not scalar, or the first generation cannot be filled.
    """
    import jax
    import jax.numpy as jnp

    from tvbo.templates.tvboptim.callbacks import _is_auto, estimate_per_cell_bytes, resolve_lane_split
    from tvbo.templates.tvboptim.fitting import _LaneMap

    names, beliefs = list(priors), list(priors.values())
    for name, belief in priors.items():
        if belief.batch_shape or belief.event_shape:
            raise ValueError(
                f"population Monte Carlo needs a scalar prior on every parameter, and the one on {name!r} has the shape {belief.shape()}"
            )
    if num_samples <= len(names):
        raise ValueError(
            f"population Monte Carlo over {len(names)} parameters needs more than {len(names)} particles, and num_samples is {num_samples}"
        )
    for setting, value, valid in (
        ("threshold_quantile", threshold_quantile, 0 < threshold_quantile <= 1),
        ("min_acceptance_rate", min_acceptance_rate, 0 < min_acceptance_rate <= 1),
        ("kernel_scale", kernel_scale, kernel_scale > 0),
        ("max_generations", max_generations, max_generations >= 1),
    ):
        if not valid:
            raise ValueError(f"population Monte Carlo cannot run with {setting}={value}")

    def proposal_keys(key, index):
        """The keys one proposal picks a particle, moves it and runs the model with."""
        return jax.random.split(jax.random.fold_in(key, index), 3)

    def from_prior(key):
        return jnp.stack([belief.sample(k) for belief, k in zip(beliefs, jax.random.split(key, len(beliefs)), strict=True)])

    def log_prior(theta):
        inside = jnp.stack([belief.support(x) for belief, x in zip(beliefs, theta, strict=True)]).all()
        density = sum(belief.log_prob(x) for belief, x in zip(beliefs, theta, strict=True))
        return jnp.where(inside, density, -jnp.inf)

    @jax.jit
    def propose(key, indices, population):
        """The parameters and the log prior density of the proposals *indices*."""

        def one(index):
            pick, move, _ = proposal_keys(key, index)
            if population is None:
                theta = from_prior(move)
            else:
                particles, log_weights, factor = population
                theta = particles[jax.random.categorical(pick, log_weights)] + factor @ jax.random.normal(move, (len(names),))
            return theta, log_prior(theta)

        return jax.vmap(one)(indices)

    # XLA crashes compiling some models under `pmap` that are not a compiled function of their own.
    distance = jax.jit(distance)
    root = jax.random.key(seed)
    per_proposal = None
    if _is_auto(n_parallel):
        per_proposal = estimate_per_cell_bytes(lambda lane: distance(*lane), (from_prior(root), root))
    n_pmap, n_vmap = resolve_lane_split(n_parallel, num_samples, per_proposal)
    width = n_pmap * n_vmap
    lanes = _LaneMap(width, n_pmap, n_vmap)
    evaluate = lanes.over(lambda lane, key: jnp.reshape(distance(lane[0], proposal_keys(key, lane[1])[2]), ()))
    max_proposals = int(np.ceil(num_samples / min_acceptance_rate))

    def generation(key, threshold, population):
        """The first *num_samples* proposals under *threshold* as (index, parameters, log prior density, distance), and the evaluations up to the last of them; None once `max_proposals` do not fill it."""
        kept, n_kept, evaluations = [], 0, 0
        shared = lanes.replicate(key)
        for start in range(0, max_proposals, num_samples):
            indices = np.arange(start, min(start + num_samples, max_proposals))
            theta, density = (np.asarray(x) for x in propose(key, indices, population))
            inside = np.flatnonzero(np.isfinite(density))
            for begin in range(0, len(inside), width):
                block = inside[begin : begin + width]
                padded = np.pad(block, (0, width - len(block)), mode="edge")
                distances = np.asarray(lanes.gather(evaluate(lanes.spread((theta[padded], indices[padded])), shared)))[
                    : len(block)
                ]
                below = distances < threshold
                kept.append((indices[block][below], theta[block][below], density[block][below], distances[below]))
                n_kept += int(below.sum())
                if n_kept >= num_samples:
                    drawn = tuple(np.concatenate(column)[:num_samples] for column in zip(*kept, strict=True))
                    return drawn, evaluations + int(np.searchsorted(indices[inside], drawn[0][-1], side="right"))
            evaluations += len(inside)
        logger.info(
            "  %d of %d proposals lie below the threshold %.6g, fewer than the %d a generation holds",
            n_kept,
            max_proposals,
            threshold,
            num_samples,
        )
        return None

    threshold, population = float(initial_threshold), None
    particles = weights = factor = distances = None
    history: dict[str, list] = {"threshold": [], "acceptance_rate": [], "evaluations": [], "effective_sample_size": []}
    for number in range(int(max_generations)):
        drawn = generation(jax.random.fold_in(root, number), threshold, population)
        if drawn is None:
            break
        (indices, moved, density, distances), evaluations = drawn
        if population is None:
            weights = np.full(num_samples, 1.0 / num_samples)
        else:
            weights = _importance_weights(density, moved, particles, weights, factor)
        particles = moved
        factor = _proposal_factor(particles, weights, kernel_scale)
        population = jnp.asarray(particles), jnp.log(jnp.asarray(weights)), jnp.asarray(factor)
        history["threshold"].append(threshold)
        history["acceptance_rate"].append(num_samples / (int(indices[-1]) + 1))
        history["evaluations"].append(evaluations)
        history["effective_sample_size"].append(1.0 / np.sum(weights**2))
        logger.info(
            "  generation %d: %s", number + 1, ", ".join(f"{name} {record[-1]:.4g}" for name, record in history.items())
        )
        threshold = min(threshold, float(np.quantile(distances, threshold_quantile)))
    if population is None:
        raise ValueError(
            f"population Monte Carlo found fewer than {num_samples} parameter sets below the initial threshold {threshold:.6g} in {max_proposals} draws from the prior; raise `initial_threshold`, lower `min_acceptance_rate`, or check that the distance is finite over the prior."
        )
    return {
        "posterior": {name: particles[:, i] for i, name in enumerate(names)},
        "weights": weights,
        "distance": distances,
        "history": {name: np.asarray(record) for name, record in history.items()},
    }
