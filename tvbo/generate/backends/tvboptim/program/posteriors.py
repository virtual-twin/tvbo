"""The Bayesian inferences of an experiment as a tvboptim program runs them."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from tvbo.generate.backends.tvboptim.analyses import linear_responses, refuse_unread_by_linear_response
from tvbo.generate.backends.tvboptim.keypaths import network_leaf_is_matrix
from tvbo.generate.backends.tvboptim.literals import literal_code, observed_code, set_literal, times
from tvbo.generate.backends.tvboptim.program.sweep_axes import refuse_noise_without_one_amplitude
from tvbo.specify.elaboration.observation_axes import observation_closure
from tvbo.specify.elaboration.pipeline import observations_by_name
from tvbo.specify.elaboration.values import iter_parameter_values


def inference_priors(known) -> dict[str, Any]:
    """The priors of each inference, by its name: the declared reference of the parameter (``name``) and the state leaf it lies at (``path``), its emitted distribution with the lowest and the highest value that draws (``lo``, ``hi``, None where it has no bound), and whether the leaf is a matrix of the network whose edges take the draw (``on_edges``) and by what factor it is put on the integration's clock.

    Raises:
        ValueError: One is on the noise amplitude of an experiment that declares none or several.
    """

    def prior(inference: str, reference: str, distribution) -> dict[str, Any]:
        path = known.parameter_keypath(reference)
        if path.startswith("noise."):
            refuse_noise_without_one_amplitude(f"inference {inference!r}, prior on {reference!r}", known)
        leaf = path.removeprefix("graph.")
        lo, hi = distribution_bounds(distribution)
        return {
            "name": reference,
            "path": path,
            "distribution": dist_expr(distribution),
            "lo": lo,
            "hi": hi,
            "on_edges": path != leaf and network_leaf_is_matrix(leaf),
            "clock_factor": known.leaf_clock_factor.get(leaf, 1.0),
        }

    return {
        "inference_priors": {
            str(inference.name): [
                prior(str(inference.name), str(key), getattr(declared, "distribution", None))
                for key, declared in (inference.priors or {}).items()
            ]
            for inference in known.inference_list
        }
    }


def population_monte_carlo(inference_list, inference_priors, experiment) -> dict[str, Any]:
    """The inferences that sample by population Monte Carlo, each by its name with what :func:`resolve_population_monte_carlo` resolves of it."""
    return {
        "population_monte_carlo": {
            str(inference.name): resolve_population_monte_carlo(inference, inference_priors[str(inference.name)], experiment)
            for inference in inference_list
            if sampler_name(inference) == "population_monte_carlo"
        }
    }


def _dist_params(dist_obj: Any) -> dict[str, float]:
    """Numeric parameters of a Distribution, tolerant of the value/label gotcha.

    A bare scalar in a keyed ``Parameter`` collection lands in ``.label`` (str), not ``.value``; accept either so YAML can write ``std: 2.0`` or ``std: {value: 2.0}``.
    """
    out: dict[str, float] = {}
    for k, p in (getattr(dist_obj, "parameters", None) or {}).items():
        v = getattr(p, "value", None)
        if v is None:
            v = getattr(p, "label", None)
        if v is not None:
            out[str(k)] = float(v)
    return out


def distribution_bounds(dist_obj: Any) -> tuple[float | None, float | None]:
    """The lowest and the highest value a Distribution draws, None where it has no such bound."""
    name, p, dom = str(getattr(dist_obj, "name", None) or "Normal"), _dist_params(dist_obj), getattr(dist_obj, "domain", None)
    if name == "Uniform":
        return (
            p.get("lo", float(getattr(dom, "lo", 0.0)) if dom else 0.0),
            p.get("hi", float(getattr(dom, "hi", 1.0)) if dom else 1.0),
        )
    return (0.0 if name in ("LogNormal", "HalfNormal") else None), None


def dist_expr(dist_obj: Any) -> str:
    """Render a Distribution as a numpyro ``dist.*`` constructor string.

    ``Normal`` -> ``dist.Normal(mean, std)``; ``Uniform`` -> ``dist.Uniform(lo, hi)`` (from ``parameters`` or ``domain``). Reuses the standard Distribution vocabulary (name + parameters/domain) as both prior and likelihood-noise family.
    """
    name = str(getattr(dist_obj, "name", None) or "Normal")
    p = _dist_params(dist_obj)
    if name in ("Normal", "Gaussian"):
        return f"dist.Normal({p.get('mean', 0.0)}, {p.get('std', p.get('sigma', 1.0))})"
    if name == "Uniform":
        lo, hi = distribution_bounds(dist_obj)
        return f"dist.Uniform({lo}, {hi})"
    if name in ("LogNormal", "HalfNormal"):
        args = ", ".join(str(v) for v in p.values())
        return f"dist.{name}({args})"
    # Fallback: pass parameters positionally.
    return f"dist.{name}({', '.join(str(v) for v in p.values())})"


def prior_written(prior: Mapping, value: str) -> str:
    """The emitted array that puts *value*, the scalar drawn from *prior*, into the state leaf the prior is on: across the edges of a matrix of the network, on the integration's clock, and on every node of a parameter with a value per node."""
    if prior["on_edges"]:
        return f"jnp.where(jnp.asarray(state.graph.weights) != 0, {value}{times(prior['clock_factor'])}, 0.0)"
    return f"jnp.broadcast_to({value}, jnp.shape(state.{prior['path']}))"


_POPULATION_MONTE_CARLO_SETTINGS = {
    "threshold_quantile": float,
    "kernel_scale": float,
    "max_generations": int,
    "min_acceptance_rate": float,
}
"""The numeric settings `Inference.parameters` gives a population Monte Carlo sampler, each with its type; `initial_threshold` stands apart because it may name an observation."""


def sampler_name(inf: Any) -> str:
    """The sampler inference *inf* declares, `nuts` where it names none."""
    return str(getattr(inf, "sampler", None) or "nuts").lower()


def resolve_population_monte_carlo(inf: Any, priors: list[dict], experiment: Any) -> dict[str, Any]:
    """One `sampler: population_monte_carlo` inference over its resolved *priors*, resolved for `population_monte_carlo_body`.

    Raises:
        ValueError: Naming the inference and the declaration it lacks or cannot use: no prior, no `distance`, a `likelihood`, an observation that is not declared, or a setting the sampler does not read.
    """
    name = str(getattr(inf, "name", "inference"))
    refuse = f"inference {name!r} declares sampler: population_monte_carlo"
    distance = getattr(inf, "distance", None)
    if not priors:
        raise ValueError(f"{refuse} and no `priors`, so it has no parameter to infer.")
    if distance is None:
        raise ValueError(
            f"{refuse} and no `distance`; name the scalar observation that measures how far the model lies from the data."
        )
    if getattr(inf, "likelihood", None) is not None:
        raise ValueError(
            f"{refuse} and a `likelihood`, which a likelihood-free sampler does not read; drop it, or declare `sampler: nuts`."
        )

    observations = observations_by_name(experiment)

    def needs(observation: str) -> str:
        if observation not in observations:
            raise ValueError(
                f"{refuse} and reads the observation {observation!r}, which the experiment does not declare (declared: {sorted(observations)})."
            )
        return set_literal(sorted(observation_closure(experiment, [observation])))

    refuse_unread_by_linear_response(
        f"inference {name!r}",
        {prior["name"]: prior["path"] for prior in priors},
        linear_responses(experiment, [str(distance)]),
    )
    declared = dict(iter_parameter_values(getattr(inf, "parameters", None)))
    threshold = declared.pop("initial_threshold", None)
    threshold_observation = None
    unknown = sorted(set(declared) - set(_POPULATION_MONTE_CARLO_SETTINGS))
    if unknown:
        raise ValueError(
            f"{refuse} and the parameters {unknown}, which it does not read; it reads {['initial_threshold', *_POPULATION_MONTE_CARLO_SETTINGS]}."
        )
    settings = {setting: _POPULATION_MONTE_CARLO_SETTINGS[setting](value) for setting, value in declared.items()}
    if threshold is not None:
        try:
            settings["initial_threshold"] = float(threshold)
        except ValueError:
            threshold_observation = str(threshold)
    return {
        "name": name,
        "priors": [prior | {"written": prior_written(prior, f"_theta[{i}]")} for i, prior in enumerate(priors)],
        "distance": str(distance),
        "distance_needs": needs(str(distance)),
        "threshold_observation": threshold_observation,
        "threshold_needs": needs(threshold_observation) if threshold_observation else None,
        "settings": {setting: literal_code(value) for setting, value in settings.items()},
        "num_samples": int(inf.num_samples),
        "seed": int(inf.seed),
        "n_parallel": getattr(getattr(inf, "execution", None), "batch_size", None) or "auto",
    }


def render_inference(
    inf: Any,
    priors: list[dict],
    derived_names: set[str],
    network_obs_names: set[str],
    asks_for: Callable[[list[str]], str],
) -> str:
    """Render the body of one Bayesian inference (numpyro NUTS/MCMC), 8-space indented.

    Mirrors the tvboptim workflow's ``make_model`` + ``MCMC(NUTS(...)).run``: sample each of the resolved *priors*, inject it into the forward config at its path, run the SAME differentiable ``model_fn``, score the observed observable under the likelihood.
    Config injection uses ``eqx.tree_at`` (functionally identical to the reference's in-place mutation). The observed data comes from the ``likelihood.source`` observation — a runtime binding or a loaded network measure — so synthetic ground-truth generation stays out of the schema.

    The two sides of the residual are emitted from different observables when the likelihood names them apart: ``source`` is evaluated once at the declared configuration and is the data, ``predicted`` is recomputed inside the model at each proposed theta. They coincide by default, which is what a recipe wants when the data enters from outside. A recipe that declares its own recording — a measurement-noise step in the forward pipeline — must separate them, because the noise is a deterministic draw and applying it to both sides subtracts it away.
    """
    name = str(getattr(inf, "name", "inference"))
    lik = getattr(inf, "likelihood", None)
    source = str((getattr(lik, "source", None) or ["recorded_ts"])[0])
    predicted = str((getattr(lik, "predicted", None) or [source])[0])
    sigma = getattr(lik, "sigma", None)
    noise_family = str(getattr(lik, "name", None) or "Normal")
    sampler = sampler_name(inf)
    if sampler != "nuts":
        raise ValueError(
            f"inference {name!r} declares sampler={sampler!r}; the tvboptim backend "
            f"draws posteriors with `nuts` and `population_monte_carlo`. Declare one of them, or add the mapping."
        )
    if lik is None:
        raise ValueError(f"inference {name!r} declares sampler: nuts and no `likelihood`, which it scores every draw with.")
    if getattr(inf, "distance", None) is not None or getattr(inf, "parameters", None):
        raise ValueError(
            f"inference {name!r} declares sampler: nuts and a `distance` or `parameters`, which it does not read; `population_monte_carlo` does."
        )
    n_warmup = int(getattr(inf, "num_warmup", None) or 1000)
    n_samples = int(getattr(inf, "num_samples", None) or 1000)
    n_chains = int(getattr(inf, "num_chains", None) or 1)
    seed = int(getattr(inf, "seed", None) or 0)

    def _obs_stmts(obs: str, cfg: str, target: str, indent: str) -> list[str]:
        """The statement that computes observable ``obs`` at config ``cfg`` into ``target``."""
        if obs in network_obs_names:
            return [f"{indent}{target} = {obs}"]
        acc = f"compute_all_observations(model_fn({cfg}), {cfg}, settle=result_transient{asks_for([obs])}).{obs}"
        return [f"{indent}{target} = {acc if obs in derived_names else observed_code(acc)}"]

    model = [f"def _bayes_model_{name}(v_obs):", "    _cfg = state"]
    for prior in priors:
        drawn = "_p_" + "".join(c if c.isalnum() else "_" for c in prior["name"])
        model += [
            f'    {drawn} = numpyro.sample("{prior["name"]}", {prior["distribution"]})',
            f"    _cfg = eqx.tree_at(lambda _s: _s.{prior['path']}, _cfg, {prior_written(prior, drawn)})",
        ]
    model += _obs_stmts(predicted, "_cfg", "_pred", "    ")
    model += [f'    numpyro.sample("obs", dist.{noise_family}(_pred, {sigma}), obs=v_obs)']

    runner = [
        f"# Observed data for '{name}': the likelihood.source observation at the declared config (runtime-bindable).",
        *_obs_stmts(source, "state", f"_v_obs_{name}", ""),
        f"_v_obs_{name} = kwargs.get('{source}', _v_obs_{name})",
        f"_nuts_{name} = numpyro.infer.NUTS(_bayes_model_{name}, dense_mass=True)",
        f"_mcmc_{name} = numpyro.infer.MCMC(_nuts_{name}, num_warmup={n_warmup}, num_samples={n_samples}, num_chains={n_chains}, progress_bar=False)",
        f"_mcmc_{name}.run(jax.random.key({seed}), _v_obs_{name})",
        f"_post_{name} = _mcmc_{name}.get_samples()",
        f"results.setdefault('inferences', Bunch())['{name}'] = InferenceResult("
        f"name='{name}', posterior=_post_{name}, "
        f"diagnostics=numpyro.diagnostics.summary(_mcmc_{name}.get_samples(group_by_chain=True)))",
    ]
    return "\n".join(f"        {ln}" for ln in (model + [""] + runner))
