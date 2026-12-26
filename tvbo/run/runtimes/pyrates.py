"""Runs a PyRates circuit in this process, stepped as the experiment declares it.

A program states the circuit as PyRates' own YAML, the models that run on its nodes and the window, and hands them to `simulate`, which joins the nodes, integrates, evaluates the outputs PyRates does not record and runs the sweeps. PyRates integrates by Euler and reads its inputs and delay lines once per step, so its solver is replaced by the step of the declared method while it runs (`_stepped_by`), and what PyRates gets wrong beside that is corrected before the circuit is read (`_corrected`).
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import itertools
import sys
import tempfile
import uuid
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tvbo.generate.backends.pyrates.circuit import CLOCK, COUPLING_SENT, PYRATES_REPL, _unrename_pyrates
from tvbo.specify.elaboration.coupling import coupling_evaluation_in_effect
from tvbo.specify.elaboration.integration import integration_method, integration_step

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class NodeModel:
    """The model that runs on some nodes of a circuit, as `simulate` reads it.

    Args:
        operator: The PyRates operator the model is written as.
        nodes: The nodes that run it, by their name in the circuit.
        rows: The row of each of them in the network's matrices.
        states: Its state variables.
        outputs: The derived variables it reports.
        parameters: The value of each parameter, one number or one per node.
        equations: Its derived variables and parameters, each the names it reads and the function of them.
        driven: The variable an external signal is fed to instead of the one it names, where the model writes that one itself.
        received: Its coupling inputs.
        timed: Whether its equations read the time.
    """

    operator: str
    nodes: list[str]
    rows: list[int]
    states: list[str]
    outputs: list[str] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)
    equations: dict[str, tuple[list[str], Callable]] = field(default_factory=dict)
    driven: dict[str, str] = field(default_factory=dict)
    received: list[str] = field(default_factory=list)
    timed: bool = False


def simulate(
    circuit: str,
    models: list[NodeModel],
    *,
    step: float,
    settle: int,
    measured: int,
    method: str,
    coupling_evaluation: str,
    joints: list[tuple] = (),
    weights=None,
    delays=None,
    labels: list[str] | None = None,
    sweeps: Mapping[str, dict] | None = None,
    inputs: Mapping[str, Any] | None = None,
    outputs=None,
    sampling_step_size: float | None = None,
    **options,
) -> dict[str, Any]:
    """The recording of the *circuit* over its *settle* and the *measured* window, both in steps of *step*, with the cells of its *sweeps*.

    Args:
        circuit: The circuit as PyRates YAML; its last template is the circuit itself.
        models: The model of each node.
        step: The integration step.
        settle: Steps before the measured window opens.
        measured: Steps of the measured window.
        method: The integration method, in any spelling `Integrator.method` takes, or ``scipy`` for PyRates' own adaptive solver.
        coupling_evaluation: Whether a coupling is evaluated ``per_step`` or ``per_stage``.
        joints: What the connections join: the sending and the receiving model by position, and the variable of each (``operator/variable``).
        weights: The weight of each connection, target by source.
        delays: The delay of each connection in the unit of *step*, target by source.
        labels: The label of each node by its row, where the network labels them.
        sweeps: The explorations, each with its ``grid``, ``map``, ``permute`` and ``observable``.
        inputs: External inputs as ``{node/operator/variable: array}``, one row per step of the whole run, each held for its step.
        outputs: The variables to record, as ``node/operator/variable`` paths or a mapping to them; every state by default.
        sampling_step_size: The time between two samples, *step* by default.
        **options: Handed to `CircuitTemplate.run` and `grid_search`.

    Raises:
        NotImplementedError: PyRates cannot step the circuit this way.
        ValueError: *inputs* names a state of a model.
    """
    from tvbo.specify.datamodel import Integrator

    adaptive = method == "scipy"
    scheme = (
        None if adaptive else Integrator(method=integration_method(method), coupling_evaluation=coupling_evaluation).enrich()
    )
    stages = [0.0] if adaptive else [0.0, *scheme.stage_times().values()]
    if len(stages) > 1 and options.get("backend") not in (None, "default", "numpy"):
        raise NotImplementedError(
            f"PyRates' {options['backend']} backend steps by its own solvers, which read an input and a delayed connection once per step, and {scheme.method} evaluates the model {len(stages)} times per step. Leave `backend` out, or integrate by Euler."
        )
    nodes = sum(len(model.nodes) for model in models)
    kept = max(1, round((sampling_step_size or step) / step))
    n_run = settle + measured
    n_steps = (n_run // kept + 1) * kept
    times = _evaluation_times(n_steps, settle, step, stages, adaptive)
    held_for = np.minimum(np.arange(len(times)) // len(stages), n_run - 1)
    signals = {_reached(path, models): np.asarray(series)[held_for] for path, series in (inputs or {}).items()}
    clocks = {f"{node}/{model.operator}/{CLOCK}": times for model in models if model.timed for node in model.nodes}
    recorded = (outputs.values() if isinstance(outputs, Mapping) else outputs) or [
        f"{node}/{model.operator}/{PYRATES_REPL.get(name, name)}"
        for model in models
        for node in model.nodes
        for name in model.states
    ]
    window = {
        "step_size": step,
        "sampling_step_size": kept * step,
        "simulation_time": n_steps * step,
        "inputs": signals | clocks,
        "outputs": {path: path for path in recorded},
        "solver": "scipy" if adaptive else "euler",
    }
    options.setdefault("float_precision", "float64")
    if nodes <= 1 or len(models) > 1:
        options.setdefault("vectorize", False)
    recording = functools.partial(_recording, models=models, labels=labels, settle=settle * step)
    with loaded(circuit) as template:
        edges, held = _join(template, models, joints, weights, delays, step, adaptive, scheme, len(stages))
        with contextlib.nullcontext() if adaptive else _stepped_by(scheme, len(stages), held):
            table = template.run(**window, **{"file_name": f"run_{uuid.uuid4().hex[:8]}", **options}).copy()
            steps = np.rint(table.index.to_numpy() / step).astype(int)
            _evaluate_outputs(table, models, edges, window["inputs"], steps, (steps - settle) * step, len(stages))
            result = recording(table)
            if sweeps:
                # A run leaves each edge a fifth entry, which a sweep cannot read.
                template.edges[:] = [edge[:4] for edge in template.edges]
                result["explorations"] = {
                    name: _sweep(template, sweep, window, recording, options) for name, sweep in sweeps.items()
                }
    return result


@contextlib.contextmanager
def loaded(circuit: str):
    """The `CircuitTemplate` of the YAML text *circuit*, whose last template it is, from a package of its own in a temporary folder, which is the working folder while the circuit is used, since PyRates writes the code it runs there."""
    import yaml
    from pyrates import clear
    from pyrates.frontend import CircuitTemplate

    _corrected()
    package, name = f"_tvbo_pyrates_{uuid.uuid4().hex[:8]}", list(yaml.safe_load(circuit))[-1]
    with tempfile.TemporaryDirectory(prefix="tvbo_pyrates_") as folder:
        Path(folder, package).mkdir()
        Path(folder, package, "__init__.py").touch()
        Path(folder, package, "model.yaml").write_text(circuit)
        sys.path.insert(0, folder)
        try:
            with contextlib.chdir(folder):
                template = CircuitTemplate.from_yaml(f"{package}.model.{name}")
                yield template
                clear(template)
        finally:
            sys.path.remove(folder)
            for module in [module for module in sys.modules if module.startswith(package)]:
                del sys.modules[module]


def _join(template, models, joints, weights, delays, step, adaptive, scheme, n_stages: int) -> tuple[list, bool]:
    """Join the nodes of *template* as *weights* and *delays* state, one edge per variable the models at its two ends join. Returns the edges, each its source, target, weight and delay in steps, and whether the delay lines are held over the stages of a step."""
    for sending, receiving, sent, received in joints if weights is not None else ():
        sender, receiver = models[sending], models[receiving]
        block = np.ix_(receiver.rows, sender.rows)
        template.add_edges_from_matrix(
            source_var=sent,
            target_var=received,
            source_nodes=sender.nodes,
            target_nodes=receiver.nodes,
            weight=np.asarray(weights)[block],
            edge_attr=None if delays is None else {"delay": np.asarray(delays)[block]},
            min_weight=0.0,
        )
    lags = [float(np.rint((attributes.get("delay") or 0.0) / step)) for *_, attributes in template.edges]
    if adaptive and any(lags):
        raise NotImplementedError(
            "PyRates's adaptive solver does not integrate delayed connections correctly. Run this network with method RungeKutta4thOrder, Heun or Euler, or on another backend."
        )
    nodes = sum(len(model.nodes) for model in models)
    held = n_stages > 1 and (any(lags) or coupling_evaluation_in_effect(scheme, nodes) == "per_step")
    if held or any(lags):
        for (*_, attributes), lag in zip(template.edges, lags, strict=True):
            attributes["delay"] = (lag + LINE_MARGIN) * step
    return [
        (source, target, attributes.get("weight", 1.0), lag)
        for (source, target, _, attributes), lag in zip(template.edges, lags, strict=True)
    ], held


def _evaluation_times(n_steps: int, settle: int, step: float, stages: list[float], adaptive: bool) -> np.ndarray:
    """When each evaluation of the model stands on tvbo's clock, which opens the measured window at zero: those of a method whose *stages* stand that many steps after the start of theirs, or, for the *adaptive* solver, which interpolates between the steps, every step and the end of the last."""
    starts = (np.arange(n_steps + adaptive) - settle) * step
    return np.add.outer(starts, np.multiply(stages, step)).ravel()


def _reached(path: str, models: list[NodeModel]) -> str:
    """The variable the input *path* (``node/operator/variable``) is fed to: the one of `NodeModel.driven` where the model writes that variable itself, named as the model or as PyRates names it.

    Raises:
        ValueError: *path* names a state of the model, whose equation has no place for an input.
    """
    node, operator, variable = path.split("/")
    model = next((model for model in models if model.operator == operator), None)
    if model is None:
        return path
    name = _unrename_pyrates(variable)
    if name in model.states:
        raise ValueError(
            f"`inputs` names {path!r}, and {name} is a state of {operator.removesuffix('_op')}, whose equation has no place for an input. Declare a stimulus event with `target_variable: {name}`, or give the input to a coupling input of the model."
        )
    return f"{node}/{operator}/{model.driven.get(name, variable)}"


def _evaluate_outputs(table: pd.DataFrame, models, edges: list, inputs: dict, steps, time, n_stages: int) -> None:
    """Give *table* a column for each algebraic output of each node, evaluated from what the whole run records, its settle included: the states, and by them what the nodes send each other over the *edges*; the parameters; the *time* of each of its *steps*; and the *inputs*, of which each step holds *n_stages* rows. A delay that reaches back before the run reads the value the run opened on, as its delay line does.

    An output that reads what the run does not record, a state the caller left out of the outputs or what a delayed edge brings from between two recorded samples, is NaN, with a warning.
    """
    if not any(model.outputs for model in models):
        return
    known, arriving = {}, {}
    driven = {tuple(path.split("/")[::2]): series[steps * n_stages] for path, series in inputs.items()}
    for model in models:
        for place, node in enumerate(model.nodes):
            stated = {name: value[place] if np.ndim(value) else value for name, value in model.parameters.items()}
            fed = {name: driven.get((node, PYRATES_REPL.get(name, name)), value) for name, value in stated.items()}
            paths = {name: f"{node}/{model.operator}/{PYRATES_REPL.get(name, name)}" for name in model.states}
            states = {name: table[path].to_numpy() for name, path in paths.items() if path in table}
            known[node] = model, {"t": time, **fed, **states}
    for source, target, weight, lag in edges:
        node, _, variable = target.split("/")
        arriving.setdefault((node, variable), []).append((*source.split("/")[::2], weight, lag))

    @functools.cache
    def value(node, name) -> tuple:
        """The variable *name* of *node* over the window, and the names it reads that the run does not record."""
        model, given = known[node]
        if name in given:
            return given[name], ()
        if name in model.states:
            return np.nan, (name,)
        if name in model.equations:
            read, function = model.equations[name]
            values, unread = zip(*(value(node, symbol) for symbol in read), strict=True) if read else ((), ())
            unread = sum(unread, ())
            return function(*values), (name,) if unread and name in model.received else unread
        variable = PYRATES_REPL.get(name, name)
        summed = driven.get((node, variable), 0.0)
        for sender, sent, weight, lag in arriving.get((node, variable), []):
            sent_values, unread = value(sender, _unrename_pyrates(sent))
            left = np.maximum(steps - int(lag), 0)
            if unread or not np.isin(left, steps).all():
                return np.nan, (name,)
            summed = summed + weight * np.broadcast_to(sent_values, len(steps))[np.searchsorted(steps, left)]
        return summed, ()

    for node, (model, _) in known.items():
        for output in model.outputs:
            values, unread = value(node, output)
            if unread:
                warnings.warn(
                    f"output {output!r} of node {node!r} is NaN: it reads {', '.join(dict.fromkeys(unread))}, which this PyRates run does not record.",
                    stacklevel=2,
                )
            table[f"{node}/{model.operator}/{output}"] = np.broadcast_to(values, len(table))


def _recording(table: pd.DataFrame, models, labels, settle: float) -> dict[str, Any]:
    """*table*, one column per variable of a node (``node/operator/variable``), as a recording that settles for *settle*, its nodes in the order of the network. PyRates samples before each step, so the first sample is the state the run opened on."""
    rows = {node: row for model in models for node, row in zip(model.nodes, model.rows, strict=True)}
    places = [
        (node, _unrename_pyrates(variable)) for node, _, variable in (str(column).split("/") for column in table.columns)
    ]
    nodes = sorted({node for node, _ in places}, key=rows.get)
    variables = list(dict.fromkeys(name for _, name in places))
    data = np.full((len(table), len(variables), len(nodes)), np.nan)
    for column, (node, name) in enumerate(places):
        data[:, variables.index(name), nodes.index(node)] = table.iloc[:, column]
    named = {"nodes": [labels[rows[node]] for node in nodes]} if labels else {}
    return {"time": np.array(table.index), "data": data, "variables": variables, "opening": 0.0, "settle": settle, **named}


def _sweep(template, sweep: dict, window: dict, recording: Callable, options: dict) -> dict[str, Any]:
    """The exploration *sweep* by PyRates' ``grid_search`` over the *window* of the run, one recording per cell."""
    from pyrates.utility import grid_search

    table, cells = grid_search(
        circuit_template=template,
        param_grid=sweep["grid"],
        param_map=sweep["map"],
        permute_grid=sweep["permute"],
        **{**window, "inputs": dict(window["inputs"])},
        **{"file_name": f"sweep_{uuid.uuid4().hex[:8]}", **options},
    )
    frames = [table.xs(cell, axis=1, level=1) for cell in cells.index]
    return {
        "axes": sweep["grid"],
        "cells": [recording(frame.set_axis(frame.columns.get_level_values(0), axis=1)) for frame in frames],
        "cell_coords": {axis: cells[axis].to_numpy(dtype=float) for axis in sweep["grid"]},
        "observable": sweep["observable"],
    }


@functools.cache
def _corrected() -> None:
    """Correct PyRates where it misreads a circuit tvbo writes, once per process."""
    _patch_pyrates_networkx_backend()
    _patch_pyrates_replace_in_expr()
    _patch_pyrates_missing_funcs()
    _patch_pyrates_update_order()
    _patch_pyrates_reserved_names()


def _patch_pyrates_networkx_backend():
    """Fix networkx 3.4+ backend dispatch conflict with PyRates.

    PyRates' ``ComputeGraph`` extends ``networkx.MultiDiGraph``.  In networkx ≥ 3.4 the ``MultiDiGraph.__new__`` is decorated with ``@nx._dispatchable`` which intercepts a ``backend`` keyword argument and tries to dispatch to a networkx graph backend.  PyRates passes ``backend='default'`` (meaning *PyRates* compute backend, not a networkx backend) through ``**kwargs`` to ``ComputeGraph(**kwargs)``.
    The decorator sees it and raises ``ImportError: 'default' backend is not installed``.

    Fix: replace ``ComputeGraph.__new__`` (and ``ComputeGraphBackProp``) with plain ``object.__new__`` so the decorator is removed.
    """
    try:
        from pyrates.backend.computegraph import ComputeGraph, ComputeGraphBackProp
    except ImportError:
        return

    def _plain_new(cls, *_args, **_kwargs):
        return object.__new__(cls)

    if getattr(ComputeGraph.__new__, "_dispatchable", False) or "argmap" in getattr(ComputeGraph.__new__, "__qualname__", ""):
        ComputeGraph.__new__ = _plain_new
    # Also check inherited __new__ from networkx
    try:
        ComputeGraph(backend="default")
    except (ImportError, TypeError):
        ComputeGraph.__new__ = _plain_new

    try:
        ComputeGraphBackProp(backend="default")
    except (ImportError, TypeError):
        ComputeGraphBackProp.__new__ = _plain_new


def _patch_pyrates_replace_in_expr():
    """Monkey-patch PyRates' replace_in_expr to use xreplace.

    PyRates uses ``expr.subs(replacements, simultaneous=True)`` which corrupts compound sub-expressions: when a ``Mul`` has two or more ``Add`` children sharing a symbol (e.g. ``a*v*(1-v)*(v-b)``), ``subs`` replaces the symbol *inside* the ``Add`` first, breaking the match for the ``Add`` replacement key. ``xreplace`` matches top-down and avoids this bug.
    """
    import pyrates.backend.parser as _pr_parser

    def _replace_in_expr_fixed(expr, replacements):
        return expr.xreplace(replacements)

    _pr_parser.replace_in_expr = _replace_in_expr_fixed


def _patch_pyrates_reserved_names():
    """Relax PyRates' variable-name reservation for SymPy collisions.

    PyRates >=1.2 rejects parameter / state-variable names that collide with a SymPy constant or function — ``Gamma``, ``gamma``, ``beta``, ``exp``, ``pi`` … — because an *undeclared* name of that form would sympify to the function/constant rather than a free symbol (e.g. ``sympify('Gamma*x')`` yields the gamma function). See ``check_vname`` in ``pyrates.frontend.template.operator``.

    tvbo declares *every* model parameter and state variable as an explicit PyRates operator variable, so PyRates' own parser resolves the name to a symbol and the collision never occurs — exactly how tvbo's parser lets a declared parameter override the SymPy built-in (see ``tvbo.specify.equations.expression.parse_eq``). We therefore keep only the genuinely PyRates-internal slot names reserved (the state vector ``y``/``dy``, the index slots, and the buffer/history name parts) and allow the rest. This is maximally flexible: a model may use ``Gamma`` as a parameter, or use the SymPy ``Gamma`` function in an equation where it is *not* declared.
    """
    import pyrates.frontend.template.operator as _pr_op
    from pyrates.ir.circuit import PyRatesException

    # Names that collide with PyRates-generated code regardless of declaration.
    _internal_names = ("y", "dy", "source_idx", "target_idx")
    _internal_parts = ("_buffer", "_delays", "_maxdelay", "_idx", "_hist")

    def _check_vname_declared_ok(v: str, vtype: str):
        # 't' is always the integration time state variable (upstream rule).
        if v == "t" and vtype != "state_var":
            vtype = "state_var"
        if v in _internal_names:
            raise PyRatesException(
                f"The variable name {v} is reserved for internal variables "
                f"created by PyRates. Please choose a different variable name."
            )
        for dpart in _internal_parts:
            if dpart in v:
                raise PyRatesException(
                    f"The variable name {v} contains the sub-string {dpart} "
                    f"which is reserved for internal variables created by "
                    f"PyRates. Please choose a different variable name."
                )
        return vtype

    _pr_op.check_vname = _check_vname_declared_ok


def _patch_pyrates_update_order():
    """Make PyRates evaluate every variable after the ones it is computed from.

    PyRates orders its algebraic updates by what each one writes, and takes that for the last input of the left-hand side. In ``index(name, places) = …``, as it writes the inputs of several nodes, the inputs stand from the longest name to the shortest, so a *name* longer than that of its places is not recognised and what reads it is computed first, from the evaluation before. The variable an index is taken of is listed last here.
    """
    from pyrates.backend.computegraph import ComputeGraph

    if hasattr(ComputeGraph._get_inputs, "__wrapped__"):
        return
    get_inputs = ComputeGraph._get_inputs

    @functools.wraps(get_inputs)
    def _indexed_last(self, n):
        inputs = get_inputs(self, n)
        arguments = getattr(getattr(self.get_var(n), "expr", None), "args", ())
        if arguments and (indexed := str(arguments[0])) in inputs:
            inputs.append(inputs.pop(inputs.index(indexed)))
        return inputs

    ComputeGraph._get_inputs = _indexed_last


def _patch_pyrates_missing_funcs():
    """Register additional math functions in PyRates' base backend.

    PyRates' compute graph only supports functions listed in ``base_funcs``.
    Functions like ``erfc``, ``erf``, and ``fmod`` are valid in SymPy/numpy but missing from PyRates' registry.  We inject them into the shared ``base_funcs`` dict which is copied by every new backend instance.

    Also patches the ExpressionParser to inject functions into already- instantiated backends via their compute graph.
    """
    from pyrates.backend.base.base_funcs import base_funcs

    _extra_funcs = {}
    if "erfc" not in base_funcs:
        _extra_funcs["erfc"] = {
            "call": "erfc",
            "func": __import__("scipy.special", fromlist=["erfc"]).erfc,
            "imports": ["scipy.special.erfc"],
        }
    if "erf" not in base_funcs:
        _extra_funcs["erf"] = {
            "call": "erf",
            "func": __import__("scipy.special", fromlist=["erf"]).erf,
            "imports": ["scipy.special.erf"],
        }
    if "fmod" not in base_funcs:
        _extra_funcs["fmod"] = {
            "call": "fmod",
            "func": np.fmod,
            "imports": ["numpy.fmod"],
        }
    if _extra_funcs:
        base_funcs.update(_extra_funcs)

        # Also monkey-patch ExpressionParser.parse_expr to inject funcs into compute graph backends that were already instantiated.
        import pyrates.backend.parser as _pr_parser

        _orig_parse_expr = _pr_parser.ExpressionParser.parse_expr

        def _patched_parse_expr(self):
            for name, info in _extra_funcs.items():
                if name not in self.cg.backend._funcs:
                    self.cg.backend._funcs[name] = info
            return _orig_parse_expr(self)

        _pr_parser.ExpressionParser.parse_expr = _patched_parse_expr


LINE_MARGIN = 2
"""The steps a PyRates edge that runs over a delay line states beyond its delay (`_with_opened_line` takes them off again): PyRates takes a delay of one step for none, and one of none beside a longer one for one step."""


def _with_opened_line(add_buffer, held: bool):
    """*add_buffer*, which gives a delayed edge its line, made to fill the line with what the sending variable is worth at the opening, where PyRates fills it with zeros; to name it for that variable, since PyRates names the indices of two variables' lines alike; and to read it `LINE_MARGIN` steps later than the edge states, or one less where it is *held*, since a held line has already taken in the step's own value (`_stepped_by`). An edge that is left without a delay reads the variable itself."""
    margin = LINE_MARGIN - held

    @functools.wraps(add_buffer)
    def add(self, node, op, var, *args, **kwargs):
        if "delays" in kwargs:
            kwargs["delays"] = [delay - margin for delay in kwargs["delays"]]
            if not any(kwargs["delays"]):
                for edge, places in zip(kwargs["edges"], kwargs["nodes"], strict=True):
                    self.edges[edge]["source_idx"] = places
                return
        else:
            edge, delay, *rest = args
            args = (edge, delay - margin * self.step_size, *rest)
        sent = var.removeprefix(COUPLING_SENT) if var.startswith(COUPLING_SENT) else ""
        add_buffer(self, node, op, var, *args, buffer_id=kwargs.pop("buffer_id", "") + sent, **kwargs)
        variables = self[f"{node}/{op}"]["variables"]
        opening = np.ravel(variables[var]["value"])
        for name, variable in variables.items():
            if name.startswith(f"{var}_buffer") and variable["vtype"] == "variable":
                rows = opening[:, None] if len(variable["shape"]) == 2 and len(opening) > 1 else opening[0]
                variable["value"] = np.broadcast_to(rows, variable["shape"]).copy() if variable["shape"] else float(opening[0])

    return add


@contextlib.contextmanager
def _stepped_by(integration, n_stages: int, held: bool):
    """PyRates' fixed-step solver replaced, for the runs made inside, by the step of the declared method (`tvbo.specify.elaboration.integration.integration_step`), the one the Python backend takes, and its delay lines opened and read as declared (`_with_opened_line`).

    A PyRates vector field reads its inputs by a counter, which here runs over the evaluations: a method of *n_stages* stages counts that many to the step, and `_evaluation_times` says when each one stands. It also moves its delay lines on each time it is evaluated. With *held* lines one evaluation at the start of the step sends the step's values, and every stage reads the lines as that left them.
    """
    from pyrates.backend.base.base_backend import BaseBackend
    from pyrates.ir.circuit import NetworkGraph

    step = integration_step(integration)

    def solve(func, args, T, dt, dts, y, t0):
        names = list(inspect.signature(func).parameters)[2:]
        lines = [line for name, line in zip(names, args, strict=True) if "_buffer" in name and "_buffered" not in name]

        def set_lines(values):
            for line, value in zip(lines, values, strict=True):
                line[...] = value

        kept = int(np.round(dts / dt))
        recorded = np.empty((int(np.round(T / dts)), np.size(y)), dtype=y.dtype)
        for n in range(int(np.round(T / dt))):
            if n % kept == 0:
                recorded[n // kept] = y
            evaluation = itertools.count(int(t0) + n * n_stages)
            if held:
                func(int(t0) + n * n_stages, y, *args)
            sent = [line.copy() for line in lines]

            def field(state, _, evaluation=evaluation, sent=sent):
                if held:
                    set_lines(sent)
                return np.array(func(next(evaluation), state, *args))

            y = step(field, y, 0.0, dt)
            if held:
                set_lines(sent)
        return recorded

    replaced = {(BaseBackend, "_solve_euler"): staticmethod(solve)}
    for method in ("_add_matrix_delay", "_add_edge_buffer"):
        if add_buffer := getattr(NetworkGraph, method, None):  # the first is absent before PyRates 1.2
            replaced[NetworkGraph, method] = _with_opened_line(add_buffer, held)
    kept_as = {(owner, name): vars(owner)[name] for owner, name in replaced}
    try:
        for (owner, name), value in replaced.items():
            setattr(owner, name, value)
        yield
    finally:
        for (owner, name), value in kept_as.items():
            setattr(owner, name, value)
