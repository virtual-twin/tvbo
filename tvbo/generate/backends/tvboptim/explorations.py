"""An exploration as a program runs it, and the observable it scores a cell by."""

from typing import Any

from tvbo.specify.elaboration.pipeline import spells_literal
from tvbo.specify.records import keyed_items, slot_of


def normalize_n_parallel(expl: Any):
    """Normalise an ``n_parallel`` (an ``Exploration``'s or ``OptimizationStarts``') to an int chunk size or ``"auto"``.

    ``"auto"`` (the schema default) defers the vmap chunk width to runtime, where the grid size is known — the generated script resolves it via :func:`tvbo.generate.backends.tvboptim.callbacks.resolve_n_vmap`. An explicit integer is passed through unchanged (``1`` = fully sequential).

    Raises:
        ValueError: if ``n_parallel`` is a non-numeric string other than ``"auto"`` (the schema allows any string, so a typo like ``"sequential"`` reaches here — fail with a clear message rather than a bare ``int()`` error).
    """
    v = getattr(expl, "n_parallel", None)
    if v is None:
        return "auto"
    if isinstance(v, str):
        s = v.strip()
        if s.lower() == "auto":
            return "auto"
        try:
            return int(s)  # numeric string (e.g. schema.py coerces an explicit int → "4")
        except ValueError:
            raise ValueError(f"{type(expl).__name__}.n_parallel must be a positive integer or 'auto', got {v!r}.") from None
    return int(v)


def refuse_untimed_parts(explorations: list[dict[str, Any]], forward_run: bool) -> None:
    """Raise where a declared timing record (``execution.timing``) has a part the generated script cannot time, or no part at all.

    *explorations* are the experiment's resolved explorations and *forward_run* whether its run integrates the base simulation, which a run with algorithms does not. An exploration is timed at its one mapped execution. A search (``strategy: nsga2``), a warm-started sweep (``sweep_seeding: from_previous``, which an adiabatic scan is) and a branch restart have none: each is a host loop over many compiled calls, compiled anew when repeated. The forward run is recorded as the part ``integration``, a name no exploration can take, since it names a slot of the experiment (`tvbo.specify.datamodel.SimulationExperiment.settle`).
    """
    untimed = [
        x["name"]
        for x in explorations
        if x["strategy"] == "nsga2" or x["branch_seed"] or x["sweep_seeding"] == "from_previous"
    ]
    if untimed:
        raise NotImplementedError(
            f"`execution.timing` times an exploration at its one mapped execution, and {', '.join(map(repr, untimed))} has none: a search, a warm-started sweep and a branch restart are host loops over many compiled calls. "
            "Time such an exploration in an experiment that declares it as a grid, or remove `execution.timing`."
        )
    if not forward_run and not explorations:
        raise NotImplementedError(
            "`execution.timing` times the forward run and the explorations, and this experiment has neither: its algorithms tune in place of the forward run and it declares no exploration, so there would be nothing to evaluate. "
            "Time the forward run in an experiment without algorithms, or remove `execution.timing`."
        )


def parse_observable_args(arguments: Any) -> list[dict[str, Any]]:
    """A scoring function call's arguments, each as ``{name, literal}`` or ``{name, obs, key}``.

    A number, boolean or list, or a string spelling a number, is a literal passed to the function as written. Any other string names an observation, ``obs.key`` selecting one of its outputs and a bare name its ``data``. An argument without a value is a runtime input the caller passes by name (``obs`` and ``key`` None).
    """
    parsed = []
    for name, arg in keyed_items(arguments, "arguments"):
        name = str(name or slot_of(arg, "name"))
        value = slot_of(arg, "value", None)
        if value is None or str(value) == "":
            parsed.append({"name": name, "obs": None, "key": None})
            continue
        if spells_literal(value):
            parsed.append({"name": name, "literal": float(value) if isinstance(value, str) else value})
        else:
            obs, _, key = value.partition(".")
            parsed.append({"name": name, "obs": obs, "key": key or "data"})
    return parsed
