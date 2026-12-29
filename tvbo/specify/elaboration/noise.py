"""Where noise acts and how strong it is, read once for every tool."""

from tvbo.specify.records import normalize_params

NOISE_SCOPE = "noise."
"""The prefix of an exploration axis that stands for every noise declaration of the experiment at once."""


def noise_sigma(noise):
    """The noise standard deviation σ off a declared ``Noise``, or ``None``.

    The one reader for every spelling the schema allows, so a recipe cannot mean a different amplitude on different backends. Each spelling has exactly one meaning:

    * ``parameters: {sigma: {value: s}}`` → ``s``. Wins whenever present.
    * ``parameters: {nsig: {value: D}}`` → ``sqrt(2 D)``. The dispersion spelling (``D = σ²/2``) — what a TVB import writes.

    Returns ``None`` when the noise declares no amplitude at all (and for a missing ``Noise``), leaving "absent" distinguishable from an explicit zero.
    """
    import math

    if not noise:
        return None
    params = normalize_params(getattr(noise, "parameters", None))
    candidates = (
        (params.get("sigma"), lambda v: v),
        (params.get("nsig"), lambda v: math.sqrt(2.0 * v)),
    )
    for source, to_sigma in candidates:
        val = getattr(source, "value", source)
        if val is None:
            continue
        val = float(val)
        return to_sigma(val) if val > 0 else 0.0
    return None


def noise_targets(noise, state_names) -> list[str]:
    """The state variables a declared ``Noise`` drives, in the order of *state_names*: those its ``targets`` names, or every one when it names none.

    The one reader of ``targets``, so a noise declared on ``y4`` drives ``y4`` alone on every backend. A noise rendered without its model passes no *state_names*, which refuses any target it declares.

    Raises:
        ValueError: A target is not one of *state_names*.
    """
    state_names = list(state_names)
    named = list(getattr(noise, "targets", None) or ())
    unknown = [name for name in named if name not in state_names]
    if unknown:
        where = (
            f"are not state variables of the model, whose state variables are {state_names}"
            if state_names
            else "only the model's state variables resolve, and the noise is rendered without one: render its experiment"
        )
        raise ValueError(f"Noise targets {unknown}, which {where}.")
    return [name for name in state_names if name in named] if named else state_names


def noise_processes(dynamics, noise) -> dict:
    """The ``Noise`` on each state variable of *dynamics*, keyed by name in model order: *noise*, an integration-level ``Noise``, where it targets the state variable (`noise_targets`), with whatever the state variable's own noise states in its place (`_overlaid`). A state variable that neither reaches is left out.

    The one reader of which declaration drives what, so everything a noise declares, its amplitude, its kind and its correlation time, is read alike on every backend and from both places.

    Raises:
        ValueError: *noise* targets a name that is not a state variable of *dynamics*.
    """
    states = getattr(dynamics, "state_variables", None) or {}
    targeted = noise_targets(noise, states) if noise else ()
    processes = {}
    for name, sv in states.items():
        own, shared = getattr(sv, "noise", None), noise if name in targeted else None
        if own or shared:
            processes[name] = _overlaid(own, shared) if own and shared else own or shared
    return processes


def _overlaid(own, noise):
    """*noise* with what *own* states in its place. A slot of *own* at its schema default states nothing, since a record written to a file spells its defaults out. Parameters are taken one by one, ``sigma`` and ``nsig`` as the two spellings of one."""
    slots = type(own).model_fields
    stated = {
        name: getattr(own, name) for name in slots if getattr(own, name) != slots[name].get_default(call_default_factory=True)
    }
    parameters = dict(noise.parameters or {})
    if noise_sigma(own) is not None:
        parameters = {name: value for name, value in parameters.items() if name not in ("sigma", "nsig")}
    return noise.model_copy(update=stated | {"parameters": parameters | dict(own.parameters or {})})


def noise_sigmas(dynamics, noise) -> dict[str, float]:
    """Each state variable of *dynamics*'s noise amplitude, keyed by name in model order: that of the ``Noise`` on it (`noise_processes`), ``0.0`` where there is none.

    The one reader of per-state amplitudes, each read by `noise_sigma`, so ``sigma`` and ``nsig`` mean here what they mean on every backend. A dynamics with no state variables drives none. A read only: nothing is written back into either record.

    Raises:
        ValueError: *noise* targets a name that is not a state variable of *dynamics*.
    """
    processes = noise_processes(dynamics, noise)
    return {name: noise_sigma(processes.get(name)) or 0.0 for name in getattr(dynamics, "state_variables", None) or {}}


def state_noise_sigmas(dynamics) -> list[float]:
    """The noise amplitude each state variable of *dynamics* declares on itself, in declaration order, ``0.0`` where it declares none."""
    return [noise_sigma(getattr(sv, "noise", None)) or 0.0 for sv in (dynamics.state_variables or {}).values()]
