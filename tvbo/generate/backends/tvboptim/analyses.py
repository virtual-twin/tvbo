"""The analyses a program computes from its run: gradients, linear responses, Lyapunov exponents and adiabatic sweeps."""

import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from tvbo.generate.backends.tvboptim.axes import ANALYSIS_OUTPUTS
from tvbo.generate.backends.tvboptim.keypaths import parameter_keypath
from tvbo.generate.backends.tvboptim.literals import set_literal
from tvbo.generate.printing.code import render_expression
from tvbo.specify.elaboration.observation_axes import observation_closure
from tvbo.specify.elaboration.pipeline import observations_by_name
from tvbo.specify.elaboration.values import to_numeric
from tvbo.specify.records import keyed_items, slot_of


def resolve_solver_kwargs(integration: Any, dt: float) -> str:
    """Map the backend-neutral ``integration.differentiation`` strategy onto native-solver kwargs, returned as a ready-to-emit string (e.g. ``"grad_horizon=100, block_size=50"``).

    ``truncation_window`` / ``checkpoint_interval`` are in ms of simulated time; the native JAX solver counts integration steps, so they are converted with ``dt``. Shared by the experiment and solver templates so the mapping lives in one place rather than being duplicated in both mako blocks.
    """
    if integration is None:
        return ""
    kwargs = []
    # Coupling evaluation across integrator stages (backend-neutral -> native flag): per_stage recomputes the coupling every solver stage (accurate); per_step (the native default) holds it constant across stages. Only emit the non-default.
    ce = getattr(integration, "coupling_evaluation", None)
    if ce is not None and str(ce) == "per_stage":
        kwargs.append("recompute_coupling_per_stage=True")
    diff = getattr(integration, "differentiation", None)
    if diff is not None:
        tw = getattr(diff, "truncation_window", None)
        if tw is not None:
            kwargs.append(f"grad_horizon={int(round(float(tw) / dt))}")
        ci = getattr(diff, "checkpoint_interval", None)
        if ci is not None:
            kwargs.append(f"block_size={int(round(float(ci) / dt))}")
    return ", ".join(kwargs)


def _analysis_solver_kwargs(solver_kwargs: str, keep_checkpoints: bool = False) -> str:
    """Drop the differentiation-truncation kwargs from a solver-kwargs string.

    ``grad_horizon`` / ``block_size`` are truncated-BPTT knobs for the optimization forward/backward pass; they are not part of an analysis diagnostic and break a tangent-space (JVP) Lyapunov spectrum — the truncation ``stop_gradient``s the early segment, so the initial-state perturbation never reaches the segment end and the leading exponent collapses to ``log(0) = -inf``. The reference analysis solves build a plain solver for the same reason. Coupling-evaluation config (``recompute_coupling_per_stage``) is kept so the diagnostic characterises the same trajectory as the main sim. ``keep_checkpoints`` keeps ``block_size`` for a reverse-mode gradient: on its own it only rematerialises each block's tape on the backward pass, so the gradient is unchanged and its memory stays bounded on a long rollout.
    """
    dropped = ("grad_horizon=",) if keep_checkpoints else ("grad_horizon=", "block_size=")
    kept = [tok for tok in (t.strip() for t in solver_kwargs.split(",")) if tok and not tok.startswith(dropped)]
    return ", ".join(kept)


def resolve_optimizer_mode(integration: Any) -> str:
    """Map the backend-neutral ``integration.differentiation.mode`` onto the native optimizer differentiation mode.

    ``reverse`` -> ``"rev"`` (reverse-mode BPTT; pairs with a ``grad_horizon`` window for truncated BPTT); ``forward`` -> ``"fwd"`` (forward-mode AD, the exact untruncated gradient for a scalar parameter). Defaults to ``"rev"`` when no differentiation strategy is declared.
    """
    diff = getattr(integration, "differentiation", None) if integration else None
    mode = getattr(diff, "mode", None) if diff is not None else None
    if mode is None:
        return "rev"
    return {"forward": "fwd", "reverse": "rev"}.get(str(mode), str(mode))


def resolve_config_access(dotted: str, coupling_keys: set[str], external_keys: set[str] = frozenset()) -> str | None:
    """State-config path for a `<scope>.<param>` reference, or None for an empty one.

    The addressing grammar of an analysis ``wrt``; :func:`parameter_keypath` owns the grammar itself, so a reference means the same thing whether it is fitted, swept, ramped or given a prior. ``external_keys`` are stimulus/external-input event names (the keys of the network's ``external_input`` dict, e.g. ``stimulus``).
    """
    if not dotted:
        return None
    return parameter_keypath(dotted, couplings=coupling_keys, external=external_keys)


_REQUIRED = object()


RUN_NOISE_KEY = "run"
"""The ``seeds`` value of a finite-difference analysis that is taken once, under the noise key the run it analyses holds, where a number draws that many keys from ``seed_base``."""


def _fd_seeds(value: Any) -> int | str:
    """A finite-difference analysis's ``seeds``: the number of noise keys it draws, or :data:`RUN_NOISE_KEY`."""
    return RUN_NOISE_KEY if value == RUN_NOISE_KEY else int(value)


_ANALYSIS_SETTINGS: dict[str, dict[str, tuple[Any, Any, str | None]]] = {
    "lyapunov": {"segment_time": (float, _REQUIRED, None), "n_steps": (int, 10, "n"), "n_exponents": (int, 1, "k")},
    "finite_difference": {
        "delta": (float, 0.3, None),
        "seeds": (_fd_seeds, 8, None),
        "seed_base": (int, 0, None),
        "stat": (str, "mean", None),
    },
    "gradient": {"mode": (str, "reverse", None)},
}
"""Each analysis type's settings as ``name: (cast, default, short alias)``; ``_REQUIRED`` marks a setting that has no meaningful default and must be declared."""


GRADIENT_TRANSFORMS = {"reverse": "jax.grad", "forward": "jax.jacfwd"}
"""The JAX transform each gradient analysis ``mode`` differentiates its observation by: reverse mode, one backward pass for every parameter, or forward mode, one pass per parameter entry."""


def analysis_settings(analysis: Any, name: str) -> dict[str, Any]:
    """An analysis's declared ``parameters`` resolved to the settings its type reads, for every renderer that emits it.

    For a type in :data:`_ANALYSIS_SETTINGS` the result holds exactly that type's settings, each read under its name or its short alias (a Lyapunov ``n``/``k`` for ``n_steps``/``n_exponents``), cast, and defaulted where the setting has a default. A Lyapunov ``segment_time`` has none: it fixes the Benettin segment in the model's time unit, so an analysis that omits it raises here, naming the observation *name*, rather than measuring on a length nobody chose. Any other type (the linear-response family) gets its declared parameters as read, and its own resolver reads the keys it needs from them.
    """
    params = {
        str(k): (v.value if hasattr(v, "value") else v) for k, v in (getattr(analysis, "parameters", None) or {}).items()
    }
    atype = str(getattr(analysis, "type", "") or "")
    spec = _ANALYSIS_SETTINGS.get(atype)
    if spec is None:
        return params
    settings: dict[str, Any] = {}
    for key, (cast, default, alias) in spec.items():
        value = params.get(key, params.get(alias, default) if alias else default)
        if value is _REQUIRED:
            raise ValueError(
                f"{atype} analysis {name!r} declares no `{key}` parameter; it has no default, so declare it under "
                f"analysis.parameters (e.g. `{key}: {{value: ...}}`)."
            )
        settings[key] = cast(value)
    return settings


def _analysis_wrt_access(wrt: list[str], coupling_keys: set[str], external_keys: set[str] = frozenset()) -> str | None:
    """Resolve an analysis ``wrt`` reference to a config path: a coupling's, an external input's, or the dynamics'."""
    return resolve_config_access(wrt[0], coupling_keys, external_keys) if wrt else None


def symbol_code(ctx: dict, expression) -> str:
    """One entry of the linear response *ctx* as emitted code, every name of the model in it a plain symbol."""
    return render_expression(expression, format="jax", parameters=ctx["syms"])


def symbol_rows(ctx: dict, matrix) -> list[str]:
    """The rows of the symbolic *matrix*, each as an emitted list."""
    return [f"[{', '.join(symbol_code(ctx, entry) for entry in row)}]" for row in matrix.tolist()]


LINEAR_RESPONSE_TYPES = frozenset({"covariance", "psd", "fisher", "stability"})
"""The analysis types evaluated on the model linearised at its operating point."""


def linear_responses(experiment: Any, names: Iterable[str]) -> list[str]:
    """The linear-response analyses of *experiment* that *names* read, sorted."""
    observations = observations_by_name(experiment)
    return sorted(
        name
        for name in observation_closure(experiment, names)
        if str(getattr(getattr(observations.get(name), "analysis", None), "type", None)) in LINEAR_RESPONSE_TYPES
    )


def refuse_unread_by_linear_response(subject: str, moved: Mapping[str, str], analyses: list[str]) -> None:
    """Refuse *subject* where a quantity it moves is not read by the linear response behind *analyses*, so that a value constant along it is never taken for a result. *moved* holds the state path of each quantity by its declared reference; the linear response reads the parameters and the declared initial state of the model, both under ``dynamics.``, and the connection weights.

    Raises:
        ValueError: Naming what is moved and the analyses that would not follow it.
    """
    unread = [name for name, path in moved.items() if not path.startswith("dynamics.") and path != "graph.weights"]
    if unread and analyses:
        raise ValueError(
            f"{subject} varies {unread}, which the linear response behind {analyses} does not follow: it reads the parameters of the model and the connection weights only. Vary a parameter of the model instead, such as a gain on its coupling input."
        )


def _one_of(name: str, setting: str, value: Any, choices: tuple[str, ...]) -> str:
    """*value* as text, refused where the analysis *name* cannot take it for its *setting*."""
    if str(value) not in choices:
        raise ValueError(f"analysis {name!r} declares `{setting}: {value}`, which is none of {', '.join(choices)}")
    return str(value)


def _lr_analysis_spec(lr_obs, model, events, op_constraint, time_si_factor, dt):
    """Resolve the linear-response analysis observations (covariance / psd / fisher) into the spec the ``lr_analysis_block`` Mako orchestrator emits — resolution only, no code strings. Provides the operating-point symbol layout (:func:`linear_response_context`), each observable's parameters, the Fisher stimulus (event → per-node target ``nodes`` + a heterogeneous-variable linearisation context), and — for a constraint-defined (Deco FIC) operating point — the unfolded constraint expression. The template owns the structure and orchestration.

    The operating-point settle steps at ``settle_dt``, capped by the experiment's own integration step: a settle step is in MODEL time units, so a fixed one is right for only one time unit — 0.1 is a tenth of a millisecond for a millisecond model and a hundred milliseconds for a second-based one, well past the stability boundary of a 10 ms inhibitory time constant. The recipe already states a step that integrates this model stably, so never exceeding it is the metadata-driven bound.
    """
    from tvbo.specify.elaboration.linear_response import (
        constraint_expr,
        linear_response_context,
        observable_terms,
    )

    cexpr = constraint_expr(model, str(op_constraint["constraint_variable"])) if op_constraint else None
    ctx = linear_response_context(model, cexpr)
    settle_dt = min(0.1, float(dt)) if dt else 0.1

    def _observed(settings):
        """The observation row of the declared `observable` of an analysis, None where it reads the first state variable."""
        return None if settings.get("observable") is None else observable_terms(model, str(settings["observable"]))

    obs_specs: list[dict[str, Any]] = []
    for name, aobs in lr_obs.items():
        an = aobs.analysis
        atype = str(an.type)
        p = analysis_settings(an, name)
        if atype == "covariance":
            # `sigma` states a UNIFORM noise amplitude; omitting it takes the per-state amplitudes the model declares (ctx['noise']). `observable` names the declared quantity whose covariance is wanted — a state variable or any derived variable, so the response can be read out through a declared cascade (BOLD) rather than off the state vector. Omitting it keeps the first state block.
            obs_specs.append(
                {
                    "type": "covariance",
                    "name": name,
                    "sigma": None if p.get("sigma") is None else float(p["sigma"]),
                    "observable": p.get("observable"),
                    "observable_terms": _observed(p),
                    "return": str(p.get("return", "covariance")),
                }
            )
        elif atype == "psd":
            obs_specs.append(
                {
                    "type": "psd",
                    "name": name,
                    "sigma": float(p.get("sigma", 0.01)),
                    "f_lo": float(p.get("f_lo", 0.1)),
                    "f_hi": float(p.get("f_hi", 50.0)),
                    "n_freq": int(p.get("n_freq", 128)),
                    "spacing": _one_of(name, "spacing", p.get("spacing", "log"), ("log", "linear")),
                }
            )
        elif atype == "stability":
            # `mode` is the real part of the mode, `amplitude` its magnitude, which also shows the nodes that follow with a lag.
            shown = _one_of(name, "return", p.get("return", "growth_rate"), ("growth_rate", "frequency", "mode", "amplitude"))
            obs_specs.append({"type": "stability", "name": name, "return": shown, "observable_terms": _observed(p)})
        elif atype == "fisher":
            _target = str(getattr(an, "target", "") or "")
            ev = (events or {}).get(_target)
            if ev is None:
                raise ValueError(
                    f"fisher analysis observation '{name}' targets stimulus event '{_target}', "
                    f"which is not defined on this experiment (available: {sorted((events or {}).keys())}). "
                    f"Declare a stimulus event with that key (event_type: stimulus, target_variable, "
                    f"target_regions)."
                )
            stim_var = str(getattr(ev, "name", None) or getattr(ev, "target_variable", None))
            # Optional `profile: <variable>` parameter: the settled value of that variable per node at each ΔI (the evoked-response profile) is returned alongside the FI curve.
            _prof = str(p.get("profile", "") or "")
            _prof_expr = None
            if _prof:
                import sympy as _sp

                _prof_expr = _sp.Symbol(_prof) if _prof in (ctx.get("svs") or []) else constraint_expr(model, _prof)
            obs_specs.append(
                {
                    "type": "fisher",
                    "name": name,
                    "fisher_ctx": {**ctx, "pernode": set(ctx["pernode"]) | {stim_var}},
                    "stim_var": stim_var,
                    "nodes": [int(x) for x in (getattr(ev, "nodes", None) or [])],
                    "sigma": float(p.get("sigma", 0.01)),
                    "dI_lo": float(p.get("dI_lo", 0.02)),
                    "dI_hi": float(p.get("dI_hi", 0.1)),
                    "dI_step": float(p.get("dI_step", 0.006)),
                    "profile": _prof,
                    "profile_expr": _prof_expr,
                }
            )
    returned = {spec["return"] for spec in obs_specs if spec["type"] == "stability"}
    return {
        "ctx": ctx,
        "op_constraint": op_constraint,
        "constraint_expr": cexpr,
        "time_scale": time_si_factor,
        "settle_dt": settle_dt,
        "spectrum": None if not returned else "rates" if returned == {"growth_rate"} else "modes",
        "obs": obs_specs,
    }


def _refuse_unhonoured_run_key(name: str, analysis: Any, settings: dict[str, Any], has_noise: bool) -> None:
    """Refuse a finite-difference analysis that declares ``seeds: run`` beside something one difference on the run's own noise key cannot honour.

    Such an analysis draws no keys, so a ``seed_base`` would seed nothing; it takes one difference, so ``stat: sem`` has no spread to report; and a run without noise holds no key to take it on.

    Raises:
        ValueError: Naming the analysis and the declaration that cannot be honoured.
    """
    declares = (
        f"finite_difference analysis {name!r} declares `seeds: {RUN_NOISE_KEY}`, one difference under the run's own noise key,"
    )
    if "seed_base" in (getattr(analysis, "parameters", None) or {}):
        raise ValueError(f"{declares} and `seed_base`, which seeds keys it does not draw; drop `seed_base`.")
    if settings["stat"] == "sem":
        raise ValueError(
            f"{declares} and `stat: sem`, the spread over keys, which one key does not have; declare a number of `seeds` or drop `stat`."
        )
    if not has_noise:
        raise ValueError(
            f"{declares} on an experiment with no noise, whose run holds no noise key; declare a number of `seeds`."
        )


def render_analysis_observations(
    analysis_obs: dict[str, Any],
    coupling_keys: set[str],
    t1_default: float,
    dt: float,
    solver_kwargs: str = "",
    model: Any = None,
    time_si_factor: float = 1.0e-3,
    events: dict[str, Any] | None = None,
    op_constraint: dict[str, Any] | None = None,
    external_keys: set[str] = frozenset(),
    has_noise: bool = True,
    *,
    asks_for: Callable[[list[str]], str],
) -> str:
    """Render the body of the generated ``compute_analysis_observations()`` function.

    Analysis observations ANALYZE the solve/loss (Lyapunov spectrum, autodiff and finite-difference gradients) rather than transforming ``result.data``. Each is emitted from its declarative ``analysis`` metadata (type + target + wrt + parameters). This lives in the adapter/Python layer — NOT the mako template — so the per-type branching can be deduped/harmonized and reused across backends; the template only interpolates the returned block. Analysis solves take the experiment's ``get_solver``, so a declared clamp or noise covariance holds in them as in the run, on integrator settings that drop the differentiation-truncation window (an optimization knob, not part of these diagnostics — see :func:`_analysis_solver_kwargs`) while keeping the coupling-evaluation config. ``time_si_factor`` is seconds per model time unit (ms -> 1e-3); the linear-response operating point rescales the Jacobian A to per-second with it, so every downstream quantity (covariance, PSD in Hz, Fisher) is physical. Returns a string whose lines are indented for a function body (4 spaces), empty string if there are no analysis observations.
    """
    # The same window the run measures. The settle is its own scan and reaches this network through `update_history`, so an analysis opens at t=0 on a settled network — and a gradient diagnostic differentiates the measured window alone, which is what the fit it diagnoses does.
    window = f"t0=0.0, t1={t1_default}, dt={dt}"
    gradient_kwargs = _analysis_solver_kwargs(solver_kwargs, keep_checkpoints=True)
    solver_kwargs = _analysis_solver_kwargs(solver_kwargs)
    # A pipeline observation arrives wrapped with its time axis; what a gradient differentiates is its value, as a scalar.
    lines: list[str] = ["_observed_value = lambda _v: jnp.squeeze(getattr(_v, 'data', _v))"]

    # Linear-response analysis (covariance / psd / fisher): all share ONE deterministic operating point, so the whole block — vector field, Jacobian, operating point (a noise-off settle, or a constraint solve for a Deco-FIC-style tuned parameter), and each observable's linear algebra — is emitted by ONE Mako orchestrator (``lr_analysis_block``): the template owns the structure AND its orchestration (partial choice, ordering, per-observable loop). Python only RESOLVES the spec (``_lr_analysis_spec``) — no Python string-emit of code bodies.
    _lr_obs = {n: a for n, a in analysis_obs.items() if str(getattr(a.analysis, "type", "") or "") in LINEAR_RESPONSE_TYPES}
    if _lr_obs and model is None:
        lines += [f"# {n}: {str(a.analysis.type)} analysis needs the model threaded — skipped." for n, a in _lr_obs.items()]
    elif _lr_obs:
        from tvbo.common import templates

        _spec = _lr_analysis_spec(_lr_obs, model, events, op_constraint, time_si_factor, dt)
        lines += templates.render_def("_linear_response.py.mako", "lr_analysis_block", spec=_spec).strip("\n").split("\n")

    # Finite-difference observations that share the exact same per-seed computation (same target, wrt, delta, seeds, seed_base) reuse ONE ``jax.lax.map`` — matching the reference, which derives fd_mean and fd_sem from a single map — rather than recomputing the seeds once per reduction. Assign a shared group id per signature.
    def _fd_signature(name, aobs):
        an = aobs.analysis
        p = analysis_settings(an, name)
        wrt = [str(w) for w in (getattr(an, "wrt", None) or [])]
        return (
            str(getattr(an, "target", None) or "loss"),
            _analysis_wrt_access(wrt, coupling_keys, external_keys),
            p["delta"],
            p["seeds"],
            p["seed_base"],
        )

    fd_group = {}  # signature -> group id
    for name, aobs in analysis_obs.items():
        if str(getattr(aobs.analysis, "type", "") or "") == "finite_difference":
            fd_group.setdefault(_fd_signature(name, aobs), f"fdgrp{len(fd_group)}")
    fd_emitted: set[tuple] = set()

    for name, aobs in analysis_obs.items():
        an = aobs.analysis
        atype = str(getattr(an, "type", "") or "")
        if atype in LINEAR_RESPONSE_TYPES:
            continue  # linear-response types are emitted together by lr_analysis_block (above)
        params = analysis_settings(an, name)
        target = str(getattr(an, "target", None) or "loss")
        wrt = [str(w) for w in (getattr(an, "wrt", None) or [])]
        access = _analysis_wrt_access(wrt, coupling_keys, external_keys)
        if atype == "lyapunov":
            seg, n, k = params["segment_time"], params["n_steps"], params["n_exponents"]
            lines += [
                f"# {name}: Benettin QR spectrum + leading Lyapunov vector on a segment solve.",
                "# Same integrator config as the main sim (coupling_evaluation) so lambda_1",
                "# matches the trajectory it characterises. Emits the exponents and the",
                f"# per-node leading-vector profile ({name}_xi, paper's xi_i).",
                f"_le_solve, _le_cfg = prepare(network, get_solver(solver_kwargs=dict({solver_kwargs})), t0=0.0, t1={seg}, dt={dt})",
            ]
            # Evaluate at the current operating point: sync `wrt` (e.g. the swept coupling) into the segment config so a K-sweep reports lambda_1(K), not at the network's fixed parameters. Optional — omit `wrt` for a static Lyapunov.
            if access:
                lines.append(f"_le_cfg = eqx.tree_at(lambda _c: _c.{access}, _le_cfg, state.{access})")
            lines.append(
                f"{', '.join(f'obs.{name}{suffix}' for suffix in ANALYSIS_OUTPUTS['lyapunov'])} = benettin_spectrum_and_vectors(_le_solve, _le_cfg, t={seg}, n={n}, k={k})"
            )
        elif atype == "gradient":
            mode = params["mode"]
            if mode not in GRADIENT_TRANSFORMS:
                raise ValueError(
                    f"gradient analysis {name!r} declares mode {mode!r}; the modes are {', '.join(map(repr, GRADIENT_TRANSFORMS))}."
                )
            lines += [
                f"# {name}: full (untruncated) {mode}-mode gradient of '{target}' wrt {wrt[0]}",
                f"_asolve_{name}, _ = prepare(network, get_solver(solver_kwargs=dict({gradient_kwargs})), {window})",
                f"def _grad_of_{name}(_p):",
                f"    _gs = eqx.tree_at(lambda _s: _s.{access}, state, _p)",
                f"    return _observed_value(compute_all_observations(_asolve_{name}(_gs), _gs, settle=settle{asks_for([target])}).{target})",
                f"obs.{name} = {GRADIENT_TRANSFORMS[mode]}(_grad_of_{name})(state.{access})",
            ]
        elif atype == "finite_difference":
            delta, seeds, seed_base = params["delta"], params["seeds"], params["seed_base"]
            on_run_key = seeds == RUN_NOISE_KEY
            if on_run_key:
                _refuse_unhonoured_run_key(name, an, params, has_noise)
            # `stat` selects the reduction over the per-seed central differences: 'mean' (default) = the seed-averaged gradient estimate; 'sem' = its standard error (std / sqrt(seeds)). A mean/sem pair on the same settings shares the single per-seed map below, so the seeds are computed once (as in the reference).
            stat = params["stat"]
            sig = _fd_signature(name, aobs)
            gid = fd_group[sig]
            arr = f"_fds_{gid}"
            if sig not in fd_emitted:
                lines += [
                    f"# per-seed central differences of '{target}' wrt {wrt[0]} (shared across its reductions)",
                    f"_asolve_{gid}, _ = prepare(network, get_solver(solver_kwargs=dict({solver_kwargs})), {window})",
                    f"_delta_{gid} = {delta}",
                    f"_keys_{gid} = "
                    + ("state.noise.key[None]" if on_run_key else f"jax.random.split(jax.random.key({seed_base}), {seeds})"),
                    f"_g0_{gid} = state.{access}",
                    f"def _fd_{gid}(_key):",
                    "    _cs = eqx.tree_at(lambda _s: _s.noise.key, state, _key)",
                    f"    _loss_at = lambda _g: _observed_value(compute_all_observations(_asolve_{gid}(eqx.tree_at(lambda _s: _s.{access}, _cs, _g)), _cs, settle=settle{asks_for([target])}).{target})",
                    f"    return (_loss_at(_g0_{gid} + _delta_{gid}) - _loss_at(_g0_{gid} - _delta_{gid})) / (2.0 * _delta_{gid})",
                    f"{arr} = jax.lax.map(_fd_{gid}, _keys_{gid})",
                ]
                fd_emitted.add(sig)
            reduce = f"jnp.std({arr}) / jnp.sqrt({seeds})" if stat == "sem" else f"jnp.mean({arr})"
            over = "on the run's noise key, " if on_run_key else "seed-averaged "
            lines += [
                f"# {name}: {over}central finite-difference {stat} of '{target}' wrt {wrt[0]}",
                f"obs.{name} = {reduce}",
            ]
        else:
            lines.append(f"# {name}: analysis type '{atype}' not yet lowered for this backend — skipped.")
    return "\n".join(f"    {ln}" for ln in lines)


def settled_rollout_call(
    where: str, called: str, arguments: Any, source: str, variables: list[str], observations: Iterable[str] = ()
) -> str:
    """The call of *called* a carried-on sweep records at each value, with the *arguments* its pipeline step declares bound as the run's monitor binds them.

    The settled rollout is ``_a``, of shape (time, variable, node). An argument that names one of *variables* is that variable's (time, node) column; ``data`` or an ``integration.`` reference is the window of *source*, (time, 1, node); an argument without a value is left out; anything else is itself. Where none reads the rollout, the column of *source* is the first argument.

    Raises:
        ValueError: An argument reads something the sweep does not hold: one of the experiment's *observations*, a dotted reference such as ``network.weight``, or an array read through ``used:``.
    """
    column = "_a[:, {}, :]".format
    at = variables.index(source)
    parts, reads_rollout = [], False
    for name, argument in keyed_items(arguments, "arguments"):
        value, used = to_numeric(slot_of(argument, "value")), slot_of(argument, "used")
        text = value if isinstance(value, str) else ""
        if used is not None or text in observations or ("." in text and not text.startswith("integration.")):
            raise ValueError(
                f"{where}: argument {name!r} reads {text or 'another result through `used:`'}, and a carried-on sweep holds the settled rollout alone; record that observation in a sweep whose points are runs of their own."
            )
        if value is None:
            continue
        if text in variables:
            parts.append(f"{name}={column(variables.index(text))}")
        elif text == "data" or text.startswith("integration."):
            parts.append(f"{name}={column(f'{at}:{at + 1}')}")
        else:
            parts.append(f"{name}={value!r}")
            continue
        reads_rollout = True
    return f"{called}({', '.join(parts if reads_rollout else [column(at), *parts])})"


def render_adiabatic_signal(signal_expr: str, var_names: list[str]) -> str:
    """Render an envelope-signal expression over recorded variables as an ``observe`` body.

    Each recorded-variable name in ``signal_expr`` (e.g. ``"y1 - y2"``) is replaced by its slice ``_r.ys[:, <index>, :]`` (a ``[n_time, n_nodes]`` view). ``<index>`` is the variable's position in the solver's recorded ordering (:func:`get_recorded_variable_names`).
    The replacement is a single alternation pass (longest names first, so a name is not matched where it is a prefix of another like ``y1`` in ``y12``); a single pass — not iterated ``re.sub`` per name — also guarantees the emitted slice text (which itself contains ``ys``/``r``) is never re-scanned and re-substituted. Lets the adiabatic-scan exploration observe an arbitrary state/derived signal declaratively, without a driver.
    """
    if not var_names:
        return str(signal_expr)
    index = {nm: i for i, nm in enumerate(var_names)}
    alt = "|".join(re.escape(nm) for nm in sorted(var_names, key=len, reverse=True))
    pattern = re.compile(rf"\b({alt})\b")
    return pattern.sub(lambda m: f"_r.ys[:, {index[m.group(0)]}, :]", str(signal_expr))


def render_recorded_observable(
    record_names: list[str],
    derived_names: list[str],
    network_obs_names: list[str],
    analysis_names: list[str],
    only_obs: list[str] | None = None,
    recorded_var_names: list[str] | None = None,
    *,
    cell: str,
    analysed: str,
) -> str:
    """Render the body of an exploration ``observable_fn`` that records a `record:` list.

    Each recorded name resolves to one of three sources: an ``analysis`` diagnostic (Lyapunov, gradients) from ``compute_analysis_observations``; a raw model channel — a state variable or a recorded auxiliary/derived variable in ``recorded_var_names`` — read from ``result.data`` at its channel index; or a declared observation from ``compute_all_observations``. The observable returns a ``Bunch`` of the named values, each with its samples' times (:func:`tvbo.run.results.observations.sampled`), which the exploration stacks over the grid into one array per name. Kept in the adapter (not the template) so the same routing serves any backend. Returns the function-body string (8-space indented for ``def observable_fn(s):`` inside the exploration function). ``cell`` are the names the cell's run is bound to and ``analysed`` the call that evaluates the analyses at it.
    """
    analysis_set = set(analysis_names)
    channel = {n: i for i, n in enumerate(recorded_var_names or [])}
    # A declared observation is a recorded name that is neither an analysis diagnostic nor a raw model channel; only those need compute_all_observations.
    obs_names = [n for n in record_names if n not in analysis_set and n not in channel]
    lines = [f"{cell} = _expl_cell(s)"]
    sourced = analysis_set & set(only_obs or ())
    if sourced or analysis_set & set(record_names):
        lines.append(f"_an_obs = {analysed}")
    if obs_names:
        # Restrict the per-cell computation to the recorded observations and their closure (passed by the caller), so non-recorded — possibly non-jittable — observations never execute inside this jitted observable.
        if only_obs is not None:
            _only = [n for n in only_obs if n not in channel]
            _handed = ", precomputed=_an_obs" if sourced else ""
            lines.append(f"_all_obs = compute_all_observations(result, s, only={set_literal(_only)}, settle=settle{_handed})")
        else:
            lines.append("_all_obs = compute_all_observations(result, s, settle=settle)")
    entries = []
    for n in record_names:
        if n in analysis_set:
            entries.append(f"{n}=_an_obs.{n}")
        elif n in channel:
            entries.append(f"{n}=ObservationResult(ys=result.data[:, {channel[n]}, ...], ts=result.ts)")
        else:
            entries.append(f"{n}=sampled(_all_obs.{n})")
    lines.append(f"return Bunch({', '.join(entries)})")
    return "\n".join(f"        {ln}" for ln in lines)
