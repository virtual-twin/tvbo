"""The canonical integration methods, the spellings they are read from, and the record of a run as its integrator takes it."""

import numpy as np

INTEGRATION_METHODS = {
    "Euler": ("eulerdeterministic", "eulerstochastic"),
    "Heun": ("heundeterministic", "heunstochastic"),
    "RungeKutta4thOrder": ("rk4", "runge_kutta", "rungekutta", "rungekutta4", "rungekutta4thorderdeterministic"),
    "Dopri5": (),
    "Dopri853": (),
    "VODE": (),
    "Identity": (),
    "Tsit5": (),
}
"""Every integration method tvbo accepts, and the extra spellings that name it.

The canonical key is the entry in ``tvbo/explore/database/integrators/`` and the label of the ontology class carrying the method's symbolic form; the tuple holds the spellings a recipe may write instead. The key itself and its lowercase form are always accepted, so only genuinely different spellings are listed — ``rk4`` for ``RungeKutta4thOrder``, the ``Deterministic``/``Stochastic`` suffixes a TVB import writes (in tvbo a method is stochastic because noise is declared, not because it is spelled so).

``Tsit5`` has no entry in the database, and the ontology holds only its name: it is an adaptive solver a backend supplies, with no closed-form update expression to render.
"""


_INTEGRATION_ALIASES = {
    spelling: canonical for canonical, spellings in INTEGRATION_METHODS.items() for spelling in (canonical.lower(), *spellings)
}


def integration_method(method, *, strict: bool = True) -> str | None:
    """The canonical name of a declared integration method. Raises on a spelling tvbo does not know.

    A recipe writes ``rk4``, ``RungeKutta4thOrder`` or ``runge_kutta`` and means one method; the ontology that holds its update expression and the adapter that picks a backend solver each need the one name. Reading the spelling through here is what stops the two from answering differently — the failure this replaces was a recipe that ran correctly on tvboptim, which knew ``rk4``, and died in the tvb template on ``'NoneType' object has no attribute 'equation'``, because the ontology did not and left the update expression unfilled.

    An unrecognised spelling raises rather than resolving to a default: silently integrating by a scheme the recipe did not ask for changes the numbers it reports. ``strict=False`` answers ``None`` for it instead, which is what a caller that only wants to look the method up needs: ``Integrator.method`` is an open vocabulary for a backend that supplies its own solver — a NetworkDynamics.jl recipe naming ``AutoTsit5`` hands that string to Julia's ``solve`` and is not a mistake — so failing to recognise a spelling may not be an error at the point of the lookup.
    """
    key = str(method or "").strip().lower()
    if key in _INTEGRATION_ALIASES:
        return _INTEGRATION_ALIASES[key]
    if not strict:
        return None
    raise ValueError(f"unknown integration method {method!r}; tvbo integrates by one of {sorted(INTEGRATION_METHODS)}")


def as_integrated(experiment, backend: str):
    """The elaborated *experiment* as *backend* integrates it, for a render and a run alike: its subnetworks lowered (`tvbo.specify.elaboration.multiscale.lower`) and, where the backend lists no `Stimuli`, its stimuli written into the models (`write_out_stimuli`); the same object where there is nothing to write.

    Raises:
        NotImplementedError: What is left needs a capability the backend does not list (`refuse_unsupported`), or a run exploration one program would have to evaluate (`tvbo.specify.elaboration.exploration.refuse_unexpanded_run_cells`).
    """
    from tvbo.specify.datamodel import Backend
    from tvbo.specify.elaboration.exploration import refuse_unexpanded_run_cells
    from tvbo.specify.elaboration.features import refuse_unsupported
    from tvbo.specify.elaboration.multiscale import lower
    from tvbo.specify.elaboration.stimuli import write_out_stimuli

    experiment = lower(experiment)
    declared = Backend.find(backend)
    if declared is not None and declared.integrates and "Stimuli" not in declared.supports:
        experiment = write_out_stimuli(experiment)
    refuse_unsupported(experiment, backend)
    refuse_unexpanded_run_cells(experiment)
    return experiment


FIXED_STEP_METHODS = frozenset({"Euler", "Heun", "RungeKutta4thOrder", "Identity"})
"""The canonical methods (:data:`INTEGRATION_METHODS`) that advance by the step the recipe declares rather than choosing their own. A backend whose solver interface adapts by default (DifferentialEquations.jl) has to be told the step and told not to adapt it, so every template that emits a solve call needs the distinction."""

SINGLE_STAGE_METHODS = frozenset({"Euler", "Identity"})
"""The canonical methods that evaluate the vector field once per step, so the coupling they see is the step's start whatever ``coupling_evaluation`` declares (`tvbo.specify.elaboration.coupling.coupling_evaluation_in_effect`)."""


def is_fixed_step(method) -> bool:
    """Whether *method* advances by a supplied step rather than choosing its own."""
    return canonical_integration_method(method) in FIXED_STEP_METHODS


def declared_integration(integration, slot: str):
    """*integration*'s *slot*, or the schema's default for it (`Integrator`'s ``ifabsent``) where the slot, or the integration itself, is absent or ``None``.

    The one source of integration defaults: a backend integrates exactly the window the recipe would serialise to, and an explicit ``None`` reads like a slot left out rather than failing on ``float(None)``.
    """
    from tvbo.specify.datamodel import Integrator

    value = getattr(integration, slot, None)
    return getattr(Integrator(), slot) if value is None else value


def canonical_integration_method(method) -> str:
    """*method* under its canonical name, :func:`integration_method`'s, or unchanged where tvbo does not know the spelling.

    An unrecognised name is passed through rather than replaced: `Integrator.method` is an open vocabulary where the backend brings its own solver (``AutoTsit5``, ``TRBDF2``), and silently rewriting it would be worse than handing it on. An undeclared method is the schema's default (:func:`declared_integration`).
    """
    name = str(method or declared_integration(None, "method"))
    return integration_method(name, strict=False) or name


def integration_window(experiment) -> dict:
    """The window a run of *experiment* integrates, and which part of it is settling rather than measurement.

    ``duration`` is the MEASURED window and ``transient_time`` is prepended to it, so the total a backend integrates is ``transient_time + duration`` and raising the settle never silently shortens the data. The one reading of the window, for every backend and for the result built from the run.

    ``method`` is returned under its canonical name (`canonical_integration_method`), whatever spelling the recipe wrote: ``euler``, ``rk4`` and ``RungeKutta4thOrder`` each reach a backend as the one name its solver table is keyed by, so no backend carries a spelling table of its own.

    A slot the recipe leaves out or writes ``None``, and every slot of an experiment without an integration, is the schema's default (`declared_integration`).

    Returns:
        ``dt``, ``duration`` (measured), ``method`` (canonicalised), ``transient_time`` in whole steps, so that the settle ends and the window opens on a step whatever was declared, ``total_duration`` (``transient_time + duration``, the window to integrate), and the same split in integration steps as ``n_transient`` and ``n_measured`` -- the first of which is the cut index between the two.
    """
    from tvbo.specify.elaboration.observation_sampling import tvb_iround

    integration = getattr(experiment, "integration", None)
    dt = float(declared_integration(integration, "step_size"))
    duration = float(declared_integration(integration, "duration"))
    n_transient = tvb_iround(float(declared_integration(integration, "transient_time")) / dt) if dt else 0
    transient = round(n_transient * dt, 12)  # rounded, so that 3 steps of 0.1 are 0.3
    return {
        "dt": dt,
        "duration": duration,
        "method": canonical_integration_method(declared_integration(integration, "method")),
        "transient_time": transient,
        "total_duration": transient + duration,
        "n_transient": n_transient,
        "n_measured": tvb_iround(duration / dt) if dt else 0,
    }


def integration_step(integration):
    """One step of *integration*'s declared method, ``step(f, x, t, dt) -> x_next`` under the vector field ``f(x, t)``, each stage at its own time (`Integrator.stage_times`), evaluated from the method's intermediate and update expressions (`Integrator.enrich`), the scheme the code-generating backends render.

    An undeclared method is the schema's default (`declared_integration`). The noise and stimulus terms of a scheme are zero here: the backends that step by it integrate no noise, and a stimulus reaches a model through its derivative function. tvbo's own integrator (`tvbo.run.integrate`), PyRates and the numcont warm-up step by it.

    Raises:
        ValueError: The method has no symbolic update expression, as an adaptive solver a backend supplies (Dopri5, VODE, Tsit5) has none.
    """
    from sympy import Symbol, lambdify

    from tvbo.specify.datamodel import Integrator
    from tvbo.specify.equations.expression import parse_eq

    scheme = (integration if integration is not None else Integrator(method=declared_integration(None, "method"))).enrich()
    update = getattr(getattr(scheme, "update_expression", None), "equation", None)
    if getattr(update, "rhs", None) is None:
        raise ValueError(
            f"tvbo steps by the integration method's update expression, and {scheme.method!r} has none: it is an "
            "adaptive solver a backend supplies. Declare Euler, Heun or RungeKutta4thOrder, or run it on a backend that supplies the solver."
        )
    stages = list((scheme.intermediate_expressions or {}).items())
    zero = {Symbol("noise"): 0, Symbol("stimulus"): 0}
    head = [Symbol("X"), Symbol("dt")]
    derivatives = [Symbol("dX0")] + [Symbol(f"d{name}") for name, _ in stages]
    stage_fns = [
        lambdify(head + derivatives[: k + 1], parse_eq(stage.equation).subs(zero), "numpy")
        for k, (_, stage) in enumerate(stages)
    ]
    update_fn = lambdify(head + derivatives, parse_eq(update).subs(zero), "numpy")

    stage_times = list(scheme.stage_times().values())

    def field(f, x, t):
        return np.asarray(f(x, t), dtype=float)

    def step(f, x, t, dt):
        d = [field(f, x, t)]
        for stage_fn, after in zip(stage_fns, stage_times, strict=True):
            d.append(field(f, stage_fn(x, dt, *d), t + after * dt))
        return np.asarray(x + update_fn(x, dt, *d), dtype=float)

    return step
