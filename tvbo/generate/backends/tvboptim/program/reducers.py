"""The reducers of a tvboptim program: how each streamed observation folds the blocks of a run, as code."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from tvbo.generate.backends.tvboptim.literals import render_jax_default
from tvbo.generate.printing.code import render_expression
from tvbo.generate.printing.verbatim import render_verbatim


def reducer(red: dict[str, Any], name: str, column: int, dt: float, tail: int | None = None) -> SimpleNamespace:
    """The reducer of the observation *name*, read from the recorded *column*, as its template lays it out: ``form`` names the block, and the rest are the numbers and the expressions of *red* (`tvbo.generate.backends.tvboptim.reductions.resolve_reduction`) in JAX.

    *tail* is the observation's trailing window in steps, which only the accumulator of every step honours.

    Raises:
        ValueError: The observation declares a trailing window on another reducer, which folds the whole run.
    """
    form = red.get("kind") or "recurrence"
    if form not in _FORMS:
        form = "median" if red.get("statistic") == "median" else "monitor" if red.get("period_steps") else "recurrence"
    if tail and form != "recurrence":
        raise ValueError(
            f"Observation {name!r} declares a trailing window ({tail} samples) on a streamed {red.get('kind')!r} reducer, which folds the whole run; drop `reduce: streaming` or the tail."
        )
    resolve = _FORMS.get(form, _observer)
    return SimpleNamespace(form=form, name=name, column=column, dt=repr(dt), tail=tail, **resolve(red))


def _comoment(red) -> dict[str, Any]:
    """A cumulative co-moment, whose states are looked up by their role, so the order a recipe lists them in cannot mis-shape one."""
    shapes = {"count": "jnp.array(0)", "mean": "jnp.zeros((n,))", "comoment": "jnp.zeros((n, n))"}
    states = list(red["states"])
    if set(states) != set(shapes):
        raise ValueError(f"co-moment reducer: the states are {sorted(shapes)}, and the recipe has {sorted(states)}.")
    return {
        "states": ", ".join(states),
        "initial": ", ".join(shapes[state] for state in states),
        "dropped": int(red.get("skip_t", 0)),
        "output": red["emit"],
    }


def _run(red) -> dict[str, Any]:
    """A recipe read out once over the run."""
    return {"states": ", ".join(red["states"]), "n_states": len(red["states"]), "add": red["add"], "output": red["emit"]}


def _array_code(expression: str, *names: str) -> str:
    return render_expression(expression, format="jax", parameters=list(names))


def _stride(red) -> dict[str, Any]:
    """A decimation of the source."""
    return {
        "every": red["ds_steps"],
        "decimated": _array_code("subsample(_block_voi, _off, _ds)", "_block_voi", "_off", "_ds"),
    }


def _convolution(red) -> dict[str, Any]:
    """A convolution of the decimated source with a kernel, at the samples it reports."""
    return {
        **_stride(red),
        "reported_every": red["tr_stride"],
        "warmup_steps": red["warmup_steps"],
        "kernel": red["kernel_call"],
        "joined": _array_code("concatenate(_ring, _block_ds)", "_ring", "_block_ds"),
        "convolved": _array_code("strided_convolve(_signal, _kernel, _tr)", "_signal", "_kernel", "_tr"),
        "scaled": red["scaling"] or "_conv",
    }


def _constants(red) -> list[tuple[str, str]]:
    """The constants of an observer, by name: a literal, or the read of one held in a store, so a large array never enters the source.

    Raises:
        ValueError: One is neither, so nothing resolved it.
    """
    bound = []
    for name, constant in (red.get("parameters") or {}).items():
        if constant.get("lazy"):
            bound.append((name, "_load_constant({!r}, {!r})".format(*constant["lazy"])))
        elif "value" in constant:
            bound.append((name, render_jax_default(constant["value"])))
        else:
            raise ValueError(
                f"observer constant {name!r} reached render unmaterialised; call resolve_reduction(obs, experiment) so a sourced or produced constant is written before emission"
            )
    return bound


def _printers(red, names) -> tuple[Callable, Callable]:
    """The printer of an equation that reads *names*, which keeps the order its text states where that is plain arithmetic, and the printer of the body of one of the observer's functions."""
    functions = {name: name for name in red.get("functions") or {}}

    def code(expression, text=None) -> str:
        authored = text and render_verbatim(text, format="jax", user_functions=functions)
        return authored or render_expression(expression, format="jax", user_functions=functions, parameters=names)

    def body(function) -> str:
        return render_expression(function["expr"], format="jax", user_functions=functions, parameters=function["args"])

    return code, body


def _steps(derived, code) -> list[SimpleNamespace]:
    """The variables an observer derives in each step, in order: an expression, or the significance of a statistic under a table of permutations (``surrogate``), the largest over its elements where ``family_reduce`` asks for one test per family."""

    def step(variable) -> SimpleNamespace:
        name, surrogate = variable["name"], variable.get("surrogate")
        if surrogate is None:
            return SimpleNamespace(name=name, value=code(variable["expr"], variable.get("text")), surrogate=None)
        permuted = surrogate["permute"]
        return SimpleNamespace(
            name=name,
            value=code(surrogate["expr"]),
            surrogate=SimpleNamespace(
                permuted=permuted,
                permutations=surrogate["perms"],
                compared=surrogate["compare"],
                over_family=surrogate.get("family_reduce"),
                observed=surrogate.get("statistic") or f"_surrstat_{name}({permuted})",
            ),
        )

    return [step(variable) for variable in derived]


def _observer(red) -> dict[str, Any]:
    """A dynamics observer: its states advance in every step, those that accumulate only past the settle, and its output is read at the end, or once per period where it reports a series.

    A state that accumulates folds the sample at the end of the settle; an observer with a memory has no predecessor there, so it starts one later. The output is written out where it is read, so only the variables that feed a state are derived in each step.
    """
    derived, constants = red.get("derived") or [], red.get("derived_constants") or []
    states = red["states"]
    names = [entry["name"] for entry in (*states, *derived, *constants)]
    code, body = _printers(red, [*names, *(red.get("parameters") or {}), red["source"], "dt", "count"])
    return {
        "source": red["source"],
        "observer_step": red.get("observer_step"),
        "constants": _constants(red),
        "functions": [(name, ", ".join(f["args"]), body(f)) for name, f in red["functions"].items()],
        "derived_constants": [(entry["name"], code(entry["expr"], entry.get("text"))) for entry in constants],
        "steps": _steps([entry for entry in derived if entry["name"] != red.get("output_name")], code),
        "states": [
            SimpleNamespace(
                name=state["name"],
                initial=f"jnp.full((n,), {state['init']!r})",
                advanced=code(state["update"], state.get("text")),
                accumulates=state["is_accumulator"],
            )
            for state in states
        ],
        "output": code(red["output"], red.get("output_text")),
        "accepted": ">=" if red.get("skip_inclusive") else ">",
        "histogram": red.get("histogram"),
        "period_steps": red.get("period_steps"),
        "observer_period": red.get("observer_period") or red.get("period_steps"),
        "output_per_step": red.get("output_per_step", True),
        "output_only": red.get("output_only"),
        "substeps": red.get("substeps", 1),
        "stride": red.get("stride", 1),
    }


def _wave(red) -> dict[str, Any]:
    """A wave detector over groups of nodes, whose equations are written for one group where ``per_group`` says how a group's nodes are gathered and which of its constants hold one entry per group. ``gate`` is what a wave has to travel to count, where the partition declares it."""
    derived = red.get("derived") or []
    names = [entry["name"] for entry in derived]
    code, body = _printers(red, [*names, *(red.get("parameters") or {}), red["source"], "dt"])
    gate = red.get("propagation")
    direction = list(gate["direction"]) if gate else []
    return {
        "source": red["source"],
        "n_groups": red["n_groups"],
        "period_steps": red["period_steps"],
        "constants": _constants(red),
        "functions": [(name, ", ".join(f["args"]), body(f)) for name, f in (red.get("functions") or {}).items()],
        "steps": _steps(derived, code),
        "outputs": ", ".join([red["corr"], f"{red['wave_present']} * 1.0", f"{red['sig_corr']} * 1.0", *direction]),
        "per_group": red.get("group_vmap"),
        "gate": gate,
        "directions": ", ".join(f"_p{k}" for k in range(len(direction))),
        "n_directions": len(direction),
    }


_FORMS = {"convolution": _convolution, "stride": _stride, "comoment": _comoment, "run": _run, "wave": _wave}
"""The reducers with a block of their own, by the kind of the reduction; any other is an observer."""
