"""The distribution a value is drawn from, and the seed of the draw."""

import math
from typing import Any

from tvbo.specify.records import keyed_items


# ── Distribution utilities, reusable across every backend ──
def samples_over_time(dist) -> bool:
    """True when *dist* is resampled at every integration step (``axis: time``), which makes its parameter a stochastic input; every other declared distribution is sampled over space, once per run or once per trial (`samples_per_trial`)."""
    return "time" in str(getattr(dist, "axis", None) or "space")


def samples_per_trial(dist) -> bool:
    """True when *dist* is sampled over space once for each trial of an ``n_trials`` ensemble (``axis: trial``) rather than once per run."""
    return "trial" in str(getattr(dist, "axis", None) or "space")


_DISTRIBUTION_FAMILIES = {
    "uniform": "uniform",
    "gaussian": "normal",
    "normal": "normal",
    "truncated_normal": "truncated_normal",
    "truncatednormal": "truncated_normal",
}


def distribution_family(name: Any) -> str | None:
    """The family a declared distribution name draws from (``uniform``, ``normal`` or ``truncated_normal``), or None for a name no emitted draw implements."""
    return _DISTRIBUTION_FAMILIES.get(str(name).lower())


def resolve_distribution(
    dist: Any, random_seed: int, *, fallback_domain: Any = None, bounds: tuple[float | None, float | None] = (0.0, 1.0)
) -> dict[str, Any]:
    """What a declared `Distribution` says to draw, with the seed that keys the draw.

    The one reading of a distribution every emitted draw shares: ``dist`` is the declared name in lower case, ``lo`` and ``hi`` the bounds of its domain (*fallback_domain* where it declares none, then *bounds*), ``mean`` and ``std`` its explicit ``mean``/``mu`` and ``std``/``sigma``/``sd`` parameters or None, ``own_seed`` whether it declares a seed, and ``seed`` that seed, which overrides *random_seed*, the run's.
    """
    domain = getattr(dist, "domain", None) or fallback_domain
    moments: dict[str, float | None] = {"mean": None, "std": None}
    for key, parameter in keyed_items(getattr(dist, "parameters", None), "parameters"):
        value = getattr(parameter, "value", None)
        name = str(getattr(parameter, "name", None) or key)
        if value is not None and name in ("mean", "mu"):
            moments["mean"] = float(value)
        elif value is not None and name in ("std", "sigma", "sd"):
            moments["std"] = float(value)
    own_seed = getattr(dist, "seed", None)
    return {
        "dist": str(getattr(dist, "name", "Uniform")).lower(),
        "lo": float(domain.lo) if domain is not None and domain.lo is not None else bounds[0],
        "hi": float(domain.hi) if domain is not None and domain.hi is not None else bounds[1],
        **moments,
        "own_seed": own_seed is not None,
        "seed": int(own_seed) if own_seed is not None else random_seed,
    }


def initial_state_distribution(sv: Any, random_seed: int) -> dict[str, Any]:
    """How a state variable's declared `distribution` draws its initial state, the one definition read by every backend that draws an initial state.

    The bounds are the distribution's own `domain`, else the state variable's, else (-1, 1) (`resolve_distribution`). A normal (`distribution_family`) is centred between them with a spread of a quarter of their width, ``{"family": "normal", "loc", "scale"}``; a uniform draws between them, ``{"family": "uniform", "lo", "hi"}``. ``seed`` is the seed `resolve_distribution` keys the draw with, the distribution's own or *random_seed*, the run's, and ``own_seed`` says which of the two it is.

    Raises:
        ValueError: Naming the variable, where the declaration says something this draw would not do: a family other than uniform or normal, a `mean` or `std` the bounds stand in for, or bounds that are not finite or not in order, from which a draw would be infinite or empty.
    """
    spec = resolve_distribution(sv.distribution, random_seed, fallback_domain=getattr(sv, "domain", None), bounds=(-1.0, 1.0))
    family = distribution_family(spec["dist"])
    if family not in ("uniform", "normal"):
        raise ValueError(
            f"{sv.name}: an initial-state distribution draws uniform or normal; `{sv.distribution.name}` is not drawn here."
        )
    if spec["mean"] is not None or spec["std"] is not None:
        raise ValueError(
            f"{sv.name}: an initial-state distribution draws from its bounds; `mean`/`std` are not read here; declare `domain`."
        )
    lo, hi = spec["lo"], spec["hi"]
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError(
            f"{sv.name}: its distribution draws the initial state between {lo} and {hi}, from "
            f"{'its own domain' if getattr(sv.distribution, 'domain', None) else 'the state variable domain'}, which is not a finite interval in order. "
            "Declare `distribution.domain` with finite bounds, lo not above hi."
        )
    seeds = {"seed": spec["seed"], "own_seed": spec["own_seed"]}
    if family == "normal":
        return {"family": "normal", "loc": (lo + hi) / 2, "scale": (hi - lo) / 4.0, **seeds}
    return {"family": "uniform", "lo": lo, "hi": hi, **seeds}


def collect_sv_distributions(model):
    """Every state variable that declares a distribution, from which `initial_state_distribution` draws its initial state, whether or not the distribution has a `domain` of its own.

    Returns list of (index, StateVariable, Distribution).
    """
    result = []
    for i, sv in enumerate(model.state_variables.values()):
        d = getattr(sv, "distribution", None)
        if d:
            result.append((i, sv, d))
    return result


def collect_param_distributions(model):
    """Collect parameters that have a distribution for heterogeneous sampling.

    Returns list of (param_name, Parameter, Distribution).
    """
    result = []
    for p_name, p in (model.parameters or {}).items():
        d = getattr(p, "distribution", None)
        if d and getattr(d, "domain", None):
            result.append((p_name, p, d))
    return result


def has_distributions(model):
    """Check if model has any distributions (SV or parameter)."""
    return bool(collect_sv_distributions(model) or collect_param_distributions(model))


def get_distribution_seed(model, default=0):
    """Find the first explicit distribution `seed`, or *default* (the experiment-global seed).

    Mirrors the seed-resolution rule: a distribution's own `seed` wins; absent one, the caller passes ``execution.random_seed`` (default 0) so the draw inherits the experiment-global seed.
    """
    for _, _, d in collect_sv_distributions(model) + collect_param_distributions(model):
        s = getattr(d, "seed", None)
        if s is not None:
            return int(s)
    return default
