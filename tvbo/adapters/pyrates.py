"""PyRates backend adapter for SimulationExperiment.

This module handles all PyRates-specific logic for running simulations, converting between TVBO and PyRates data formats, and computing outputs.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import itertools
import os
import shutil
import sys
import tempfile
import uuid
import warnings
from typing import TYPE_CHECKING

import numpy as np

from tvbo.adapters.base import (
    BaseAdapter,
    baked_opening,
    coupling_evaluation_in_effect,
    dense_matrix,
    node_initial_states,
    node_parameter_arrays,
    run_seed,
)
from tvbo.adapters.smallscale.lowering import node_dynamics_name
from tvbo.behaviour.network import _holds_tract
from tvbo.codegen.code import inline_functions

# Single source of truth (forward map + derived reverse) lives in tvbo/codegen/pyrates.py; re-imported here and used by the model template so the rename mapping is defined exactly once. See PYRATES_REPL there.
from tvbo.codegen.pyrates import (  # noqa: F401
    CLOCK,
    COUPLING_SENT,
    PYRATES_REPL,
    _unrename_pyrates,
    circuit_label,
    coupling_reads,
    driven_input,
    joined,
    network_operator,
    sent_openings,
)
from tvbo.codegen.templater import time_dependent_equations
from tvbo.parse.expression import function_bodies, parse_eq
from tvbo.templates.tvboptim.utils import active_stimulus_events
from tvbo.utils import as_list, connections_delayed, network_couplings

if TYPE_CHECKING:
    import pandas as pd

    from tvbo.classes.experiment import SimulationExperiment
    from tvbo.data.types import ExperimentResult, SimulationResult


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

    tvbo declares *every* model parameter and state variable as an explicit PyRates operator variable, so PyRates' own parser resolves the name to a symbol and the collision never occurs — exactly how tvbo's parser lets a declared parameter override the SymPy built-in (see ``tvbo.parse.expression.parse_eq``). We therefore keep only the genuinely PyRates-internal slot names reserved (the state vector ``y``/``dy``, the index slots, and the buffer/history name parts) and allow the rest. This is maximally flexible: a model may use ``Gamma`` as a parameter, or use the SymPy ``Gamma`` function in an equation where it is *not* declared.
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
    """PyRates' fixed-step solver replaced, for the runs made inside, by the step of the declared method (`tvbo.run.compgraph.integration_step`), the one the Python backend takes, and its delay lines opened and read as declared (`_with_opened_line`).

    A PyRates vector field reads its inputs by a counter, which here runs over the evaluations: a method of *n_stages* stages counts that many to the step, and `PyRatesAdapter._evaluation_times` says when each one stands. It also moves its delay lines on each time it is evaluated. With *held* lines one evaluation at the start of the step sends the step's values, and every stage reads the lines as that left them.
    """
    from pyrates.backend.base.base_backend import BaseBackend
    from pyrates.ir.circuit import NetworkGraph

    from tvbo.run.compgraph import integration_step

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


def _legacy_input_variable(dynamics):
    """``I_ext`` where *dynamics* actually declares it, else nothing.

    The historic default for a stimulus with no event to name its target. Checked against the model rather than assumed, so a model that calls its drive anything else fails loudly instead of being handed an input key for a variable it does not have.
    """
    if dynamics is None:
        return None
    declared = set()
    for collection in ("state_variables", "parameters", "coupling_inputs", "derived_variables"):
        declared |= set(getattr(dynamics, collection, None) or {})
    return "I_ext" if "I_ext" in declared else None


def _measured(result, settle: float, step: float):
    """*result* cut to the measured window, on the clock that opens there. PyRates samples before each step, so a run one sample longer, without the state it opens on, is sampled after each step as on every other backend; that state and the *settle* before the window are dropped together."""
    result = result.set_axis(np.asarray(result.index, dtype=float) - settle)
    return result.loc[result.index > step / 4]


class PyRatesAdapter(BaseAdapter):
    """Adapter for running SimulationExperiment via PyRates backend."""

    DELAY_CARRIERS = ("delay", "length")
    """Explicit per-edge delays are used as they are; tract lengths are converted through `Network.calculate_delays`."""

    def __init__(self, experiment: SimulationExperiment):
        """Initialize adapter with experiment reference.

        Parameters
        ----------
        experiment : SimulationExperiment
            The experiment to run.
        """
        super().__init__(experiment)

    def run(
        self,
        solver: str | None = None,
        inputs: dict | None = None,
        outputs: dict[str, str] | list[str] | None = None,
        matrix_edge_threshold: int = 100,
        **kwargs,
    ) -> ExperimentResult:
        """Run simulation and explorations using PyRates backend.

        Handles both integration and grid-search explorations in a single call, sharing YAML export / circuit load across both.

        Parameters
        ----------
        solver : str, optional
            The integration method to step by (Euler, Heun, RungeKutta4thOrder, in any spelling `integration.method` takes), or "scipy" for PyRates' own adaptive solver. Defaults to the experiment's integration.
        inputs : dict, optional
            External inputs as {node/op/var: array}, in place of the experiment's stimuli. An array holds one row per integration step of the whole run, the settle (``transient_time``) first and the measured ``duration`` after it, and each row is held for its step.
        outputs : dict or list[str], optional
            Variables to monitor, as {column: node/op/var} or as node/op/var paths. If None, monitors all state variables.
        matrix_edge_threshold : int, optional
            For networks with N > threshold nodes, use add_edges_from_matrix instead of YAML edges for efficiency. Default is 100.
        **kwargs
            Additional kwargs passed to circuit.run() / grid_search().

        Returns:
        -------
        ExperimentResult
        """
        from pyrates import clear

        from tvbo.data.types import ExperimentResult
        from tvbo.datamodel import Integrator

        self.refuse_unrenderable()

        _patch_pyrates_networkx_backend()
        _patch_pyrates_replace_in_expr()
        _patch_pyrates_missing_funcs()
        _patch_pyrates_update_order()
        _patch_pyrates_reserved_names()

        exp = self.experiment
        window = self.get_integration_info()
        scheme = exp.integration
        adaptive = (solver or window["method"]) == "scipy"
        if scheme is None or solver is not None:
            evaluation = self.declared_integration(scheme, "coupling_evaluation")
            scheme = Integrator(method=solver or window["method"], coupling_evaluation=evaluation)
        if not adaptive:
            scheme.enrich()
        stages = [0.0] if adaptive else [0.0, *scheme.stage_times().values()]
        if len(stages) > 1 and kwargs.get("backend") not in (None, "default", "numpy"):
            raise NotImplementedError(
                f"PyRates' {kwargs['backend']} backend steps by its own solvers, which read an input and a delayed connection once per step, and {scheme.method} evaluates the model {len(stages)} times per step. Leave `backend` out, or integrate by Euler."
            )

        # Check network size for matrix-based edges
        network = getattr(exp, "network", None)
        n_nodes = self._get_node_count(network)
        use_matrix_edges = hasattr(network, "matrix") and (
            n_nodes > matrix_edge_threshold or bool(network_couplings(network)) or not network._placed_edges()
        )

        # ── Shared setup: single YAML export + circuit load ──────────
        circuit, tmpdir, pkg_name = self._load_circuit_from_yaml(include_edges=not use_matrix_edges)

        try:
            # For large networks, add edges via matrix
            if use_matrix_edges:
                self._add_edges_from_matrix(circuit, network)
            if adaptive and any(np.any(attributes.get("delay") or 0.0) for *_, attributes in circuit.edges):
                raise NotImplementedError(
                    "PyRates's adaptive solver does not integrate delayed connections correctly. Run this network with method RungeKutta4thOrder, Heun or Euler, or on another backend."
                )
            delays = [float(np.rint((attributes.get("delay") or 0.0) / window["dt"])) for *_, attributes in circuit.edges]
            held = len(stages) > 1 and (any(delays) or coupling_evaluation_in_effect(scheme, n_nodes) == "per_step")
            if held or any(delays):
                for (*_, attributes), delay in zip(circuit.edges, delays, strict=True):
                    attributes["delay"] = (delay + LINE_MARGIN) * window["dt"]
            self._set_node_values(circuit)
            edges = [
                (source, target, attributes.get("weight", 1.0), delay)
                for (source, target, _, attributes), delay in zip(circuit.edges, delays, strict=True)
            ]

            kept = max(1, round((kwargs.pop("sampling_step_size", None) or window["dt"]) / window["dt"]))
            n_run = window["n_transient"] + window["n_measured"]
            n_steps = (n_run // kept + 1) * kept
            times = self._evaluation_times(n_steps, stages, adaptive)
            if inputs is None:
                signals = self._stimulus_inputs(times)
            else:
                rows = np.minimum(np.arange(len(times)) // len(stages), n_run - 1)
                signals = {path: np.asarray(series)[rows] for path, series in inputs.items()}
            states = self._build_outputs()
            if outputs is not None:
                columns = {path: column for column, path in states.items()}
                states = {
                    columns.get(path, path): path for path in (outputs.values() if isinstance(outputs, dict) else outputs)
                }
            simulated = {
                "step_size": window["dt"],
                "sampling_step_size": kept * window["dt"],
                "simulation_time": n_steps * window["dt"],
                "inputs": {self._reached(path): series for path, series in signals.items()} | self._clock_inputs(times),
                "outputs": states,
                "solver": "scipy" if adaptive else "euler",
            }

            # PyRates vectorize=True breaks for single-node and heterogeneous
            kwargs.setdefault("float_precision", "float64")
            if "vectorize" not in kwargs:
                if n_nodes <= 1 or self._is_heterogeneous():
                    kwargs["vectorize"] = False

            run_id = uuid.uuid4().hex[:8]

            # ── Integration ──────────────────────────────────────────
            sim_result = None
            expl_results = {}
            with contextlib.nullcontext() if adaptive else _stepped_by(scheme, len(stages), held):
                if exp.integration:
                    result_df = circuit.run(**simulated, **{"file_name": f"pyrates_run_{pkg_name}_{run_id}", **kwargs})
                    result_df = _measured(result_df, window["transient_time"], window["dt"]).copy()
                    result_df = self._compute_outputs(result_df, edges, simulated["inputs"], len(stages))
                    sim_result = self._df_to_simulation_result(result_df)

                # ── Explorations ─────────────────────────────────────
                if exp.explorations:
                    circuit.edges[:] = [
                        edge[:4] for edge in circuit.edges
                    ]  # a run leaves a fifth entry, which a sweep cannot read
                    expl_results = self._run_explorations(circuit, simulated, pkg_name, **kwargs)

        finally:
            try:
                clear(circuit)
            except Exception:
                pass
            self._cleanup(tmpdir, pkg_name)

        return ExperimentResult(
            integration=sim_result,
            explorations=expl_results or None,
            source=exp,
            name=getattr(exp, "label", None),
        )

    def _reached(self, path: str) -> str:
        """The variable the input *path* (``node/operator/variable``) is fed to: `driven_input` where the model writes that variable itself, named as the model or as PyRates names it.

        Raises:
            ValueError: *path* names a state no stimulus event of the experiment drives, whose equation has no place for an input.
        """
        node, operator, variable = path.split("/")
        model = self.build_dynamics_dict().get(operator.removesuffix("_op"))
        if model is not None:
            written = [*coupling_reads(model, getattr(self.experiment, "network", None)), *model.state_variables]
            spelled = PYRATES_REPL.get(variable, variable)
            name = next((name for name in written if PYRATES_REPL.get(name, name) == spelled), None)
            if name in model.state_variables and name not in {
                str(event.name) for event in active_stimulus_events(self.experiment)
            }:
                raise ValueError(
                    f"`inputs` names {path!r}, and {name} is a state of {model.name}, which only a stimulus event adds to. Declare an event with `target_variable: {name}`, or give the input to a coupling input of the model."
                )
            if name:
                variable = driven_input(name)
        return f"{node}/{operator}/{variable}"

    def _run_explorations(self, circuit, simulated: dict, pkg_name: str, **kwargs) -> dict:
        """Run all explorations using PyRates native ``grid_search``, on the circuit and the *simulated* window, inputs, outputs and solver of the integration.

        Returns:
        -------
        dict
            ``{exploration_name: ExplorationResult}``
        """
        from pyrates.utility import grid_search

        explorations = self.experiment.explorations
        window = self.get_integration_info()

        from tvbo.run.cells import redraws

        results = {}
        for expl_name, expl in explorations.items():
            if redraws(expl):
                raise NotImplementedError(
                    f"Exploration '{expl_name}' draws the initial state of every point anew (`sweep_seeding: redrawn`), and the pyrates backend opens every point from the declared initial values. Run the exploration on tvboptim."
                )
            param_grid, param_map, axes = self._build_param_grid_and_axes(expl)
            if not param_grid:
                continue

            # 'product' → permute_grid=True (Cartesian), 'zip' → pairwise
            permute = getattr(expl, "mode", "product") != "zip"

            gs_kwargs = dict(kwargs)
            gs_kwargs.setdefault(
                "file_name",
                f"pyrates_gs_{pkg_name}_{expl_name}_{uuid.uuid4().hex[:8]}",
            )

            results_df, results_map = grid_search(
                circuit_template=circuit,
                param_grid=param_grid,
                param_map=param_map,
                permute_grid=permute,
                **{**simulated, "inputs": dict(simulated["inputs"])},
                **gs_kwargs,
            )

            results[expl_name] = self._df_to_exploration_result(
                _measured(results_df, window["transient_time"], window["dt"]), results_map, axes, expl, expl_name
            )

        return results

    def _build_param_grid_and_axes(self, expl) -> tuple:
        """Translate a TVBO ``Exploration`` into PyRates ``param_grid``, ``param_map``, and axes.

        Uses ``_pyrates_node_map()`` to resolve operator/node naming, so the generated paths match the YAML template exactly.

        Returns:
        -------
        tuple
            ``(param_grid, param_map, axes)``
        """
        from tvbo.utils import Bunch

        dynamics_dict = self.build_dynamics_dict()
        nmap = self._pyrates_node_map()

        param_grid: dict = {}
        param_map: dict = {}
        axes: list = []

        for axis in as_list(expl.space):
            ref = str(axis.parameter)
            # Dotted ref "Dynamics.param": the prefix names the dynamics class and the suffix the parameter. Keep them separate — the parameter name drives variable resolution while the full ref stays the unique grid key.
            if "." in ref:
                dyn_class, param_name = ref.split(".", 1)
            else:
                dyn_class, param_name = None, ref
            domain = getattr(axis, "domain", None)

            # Get sweep values
            explored = getattr(axis, "explored_values", None)
            if explored:
                values = np.array([float(v) for v in explored])
            elif domain:
                lo, hi, n = float(domain.lo), float(domain.hi), int(domain.n)
                values = (
                    np.logspace(np.log10(lo), np.log10(hi), n)
                    if getattr(domain, "log_scale", False)
                    else np.linspace(lo, hi, n)
                )
            elif getattr(axis, "values", None) is not None:
                raise NotImplementedError(
                    f"Exploration '{getattr(expl, 'name', '')}': the axis '{ref}' takes its points from another result's array (`values`), and the pyrates backend sweeps only the points an axis lists or bounds. List them under `explored_values`, or run the exploration on tvboptim."
                )
            else:
                continue

            # Grid key = the full dotted ref. PyRates treats it as an opaque label (grid_search only ever looks up param_map[key]), so it stays unique even when two axes sweep the same parameter name on different dynamics. A repeated key means the same axis was listed twice.
            grid_key = ref
            if grid_key in param_grid:
                raise ValueError(
                    f"Exploration '{getattr(expl, 'name', '')}' lists the axis "
                    f"'{ref}' more than once; each swept parameter must be unique."
                )
            param_grid[grid_key] = list(values)

            # Harmonized axis name = the dotted reference (== Exploration.space key, matching every other backend); `key` carries the PyRates grid key (== results_map column) so consumers never re-derive it from the name.
            ax = Bunch(name=ref, n=len(values), explored_values=values, key=grid_key)
            axes.append(ax)

            # Prefer the class the prefix names, so `A.w` and `B.w` reach their own nodes.
            py_name = PYRATES_REPL.get(param_name, param_name)
            resolved = None
            if dyn_class and dyn_class in dynamics_dict and param_name in (dynamics_dict[dyn_class].parameters or {}):
                resolved = dyn_class
            else:
                for dyn_name, dyn in dynamics_dict.items():
                    if param_name in (dyn.parameters or {}):
                        resolved = dyn_name
                        break
            info = (resolved is not None and nmap.get(resolved)) or next(iter(nmap.values()))
            param_map[grid_key] = {
                "vars": [f"{info['op']}/{py_name}"],
                "nodes": info["nodes"],
            }

        return param_grid, param_map, axes

    def _df_to_exploration_result(
        self,
        results_df: pd.DataFrame,
        results_map: pd.DataFrame,
        axes: list,
        expl,
        expl_name: str,
    ):
        """Build ``ExplorationResult`` from PyRates ``grid_search`` output DataFrames.

        PyRates returns:
        * ``results_df``: MultiIndex columns ``(output_var, condition_name)``, rows = time points.
        * ``results_map``: rows indexed by condition_name, columns = param names.

        The resulting ``ExplorationResult`` stores a ``(n_conditions, n_time, n_vars)`` time-series array together with axes metadata.
        """
        import pandas as pd

        from tvbo.data.types import ExplorationResult

        exp = self.experiment
        dt = getattr(exp.integration, "step_size", None) if exp.integration else None

        cols = results_df.columns
        if isinstance(cols, pd.MultiIndex):
            output_vars = list(cols.get_level_values(0).unique())
        else:
            output_vars = ["output"]

        n_conditions = len(results_map)
        n_time = len(results_df)
        n_vars = len(output_vars)

        results_arr = np.zeros((n_conditions, n_time, n_vars), dtype=np.float64)

        for c_idx, cond_name in enumerate(results_map.index):
            if isinstance(cols, pd.MultiIndex):
                for v_idx, var_name in enumerate(output_vars):
                    col_data = results_df[var_name][cond_name]
                    if hasattr(col_data, "values"):
                        col_data = col_data.values
                    results_arr[c_idx, :, v_idx] = np.asarray(col_data).squeeze()
            else:
                results_arr[c_idx, :, 0] = results_df[cond_name].values.squeeze()

        # PyRates enumerates grid conditions in its own order (first axis fastest), but every other backend — and ExplorationResult.as_grid() — assumes the canonical C-order (axes[0] slowest … axes[-1] fastest). Reorder here by matching each condition's parameter values back to the axis coordinate indices, so `as_grid()` labels the grid correctly across all backends.
        _axis_vals = [getattr(ax, "explored_values", None) for ax in axes]
        grid_shape = tuple(0 if v is None else len(v) for v in _axis_vals)
        if len(grid_shape) > 1 and 0 not in grid_shape and int(np.prod(grid_shape)) == n_conditions:
            # Use the grid key carried on the axis (== results_map column); fall back to the trailing name segment only for axes built elsewhere.
            bare = [getattr(ax, "key", None) or str(getattr(ax, "name", "")).rsplit(".", 1)[-1] for ax in axes]
            vals = [np.asarray(v, dtype=float) for v in _axis_vals]
            ordered = np.empty_like(results_arr)
            filled = np.zeros(n_conditions, dtype=bool)
            for c_idx, cond_name in enumerate(results_map.index):
                midx = tuple(
                    int(np.argmin(np.abs(vals[k] - float(results_map.loc[cond_name, bare[k]])))) for k in range(len(axes))
                )
                pos = int(np.ravel_multi_index(midx, grid_shape))
                ordered[pos] = results_arr[c_idx]
                filled[pos] = True
            # Only adopt the reorder when it is a clean permutation (every cell filled exactly once). Degenerate axes with duplicate swept values collide, which would leave uninitialised cells — keep the original order in that case.
            if filled.all():
                results_arr = ordered

        observable = None
        obs = getattr(expl, "observable", None)
        if obs is not None:
            observable = getattr(obs, "function", None)

        return ExplorationResult(
            name=expl_name,
            axes=axes,
            results=results_arr,
            observable=observable,
            dt=dt,
            output_names=output_vars,
        )

    def _get_node_count(self, network) -> int:
        """Get number of nodes in network."""
        if network is None:
            return 0
        return getattr(network, "number_of_nodes", 0) or (
            len(network.nodes) if hasattr(network, "nodes") and network.nodes else 0
        )

    def _is_heterogeneous(self) -> bool:
        """Check if the experiment has heterogeneous dynamics (multiple models).

        PyRates vectorize=True cannot handle circuits where different nodes have different operators (different parameter counts / state variables).
        """
        dynamics_dict = self.build_dynamics_dict()
        return len(dynamics_dict) > 1

    def _pyrates_node_map(self) -> dict:
        """Map each dynamics model to its PyRates operator name and node labels.

        Mirrors the naming conventions of the PyRates YAML template exactly, so output paths and param_map entries resolve correctly.

        Returns:
        -------
        dict
            ``{dyn_name: {'op': str, 'nodes': list[str], 'rows': list[int]}}``, ``rows`` the place of each node in the network's matrices.
        """
        dynamics_dict = self.build_dynamics_dict()
        exp = self.experiment
        network = getattr(exp, "network", None)

        nmap: dict[str, dict] = {}

        if network and hasattr(network, "nodes") and network.nodes:
            # Schema-based Network: each node declares its dynamics
            default_dyn = next(iter(dynamics_dict), None)
            for row, node in enumerate(network.nodes):
                label = circuit_label(getattr(node, "label", None) or f"node_{node.id}")
                dyn_name = node_dynamics_name(node, default_dyn)
                if dyn_name:
                    nmap.setdefault(dyn_name, {"op": f"{dyn_name}_op", "nodes": [], "rows": []})
                    nmap[dyn_name]["nodes"].append(label)
                    nmap[dyn_name]["rows"].append(row)
        elif network is not None:
            # Base Network/Connectome: all nodes share the default dynamics
            n_nodes = getattr(network, "number_of_nodes", 0)
            weights = dense_matrix(network, "weight")
            if weights is not None:
                n_nodes = weights.shape[0]
            if hasattr(network, "node_labels") and network.node_labels:
                labels = [circuit_label(lbl) for lbl in network.node_labels]
            elif hasattr(network, "region_labels") and network.region_labels:
                labels = [circuit_label(lbl) for lbl in network.region_labels]
            else:
                labels = [f"node_{i}" for i in range(n_nodes)]
            dyn_name = next(iter(dynamics_dict))
            nmap[dyn_name] = {"op": f"{dyn_name}_op", "nodes": labels, "rows": list(range(len(labels)))}
        else:
            # Single dynamics → node 'p' (matches YAML template)
            for dyn_name in dynamics_dict:
                nmap[dyn_name] = {"op": f"{dyn_name}_op", "nodes": ["p"], "rows": [0]}

        return nmap

    def _node_models(self) -> list[tuple]:
        """Each model of the circuit with the operator and the nodes that run it (`_pyrates_node_map`)."""
        models = self.build_dynamics_dict()
        return [(models[name], info) for name, info in self._pyrates_node_map().items()]

    def _load_circuit_from_yaml(self, include_edges: bool = True) -> tuple:
        """Load PyRates circuit from YAML template.

        Returns:
        -------
        tuple
            (circuit, tmpdir, pkg_name) for cleanup
        """
        from pyrates.frontend import CircuitTemplate

        exp = self.experiment

        # Export to PyRates YAML
        yaml_content = exp.to_yaml(format="pyrates", edges=include_edges)

        # Create temporary package
        tmpdir = tempfile.mkdtemp(prefix="tvbo_pyrates_")
        pkg_name = f"_tvbo_pyrates_{uuid.uuid4().hex[:8]}"
        pkg_path = os.path.join(tmpdir, pkg_name)
        os.makedirs(pkg_path, exist_ok=True)
        open(os.path.join(pkg_path, "__init__.py"), "w").close()

        yaml_path = os.path.join(pkg_path, "model.yaml")
        with open(yaml_path, "w") as f:
            f.write(yaml_content)

        sys.path.insert(0, tmpdir)

        # Get circuit name
        network = getattr(exp, "network", None)
        dynamics = getattr(exp, "dynamics", None)

        if network is not None:
            circuit_name = circuit_label(getattr(network, "label", None) or getattr(network, "name", None) or "tvbo_circuit")
        elif dynamics is not None:
            model_name = getattr(dynamics, "name", None) or "tvbo_model"
            circuit_name = f"{model_name}_circuit"
        else:
            circuit_name = "tvbo_circuit"

        circuit = CircuitTemplate.from_yaml(f"{pkg_name}.model.{circuit_name}")
        return circuit, tmpdir, pkg_name

    def _cleanup(self, tmpdir: str, pkg_name: str) -> None:
        """Clean up temporary files and modules."""
        if tmpdir in sys.path:
            sys.path.remove(tmpdir)
        modules_to_remove = [k for k in sys.modules if k.startswith(pkg_name)]
        for mod in modules_to_remove:
            del sys.modules[mod]
        shutil.rmtree(tmpdir, ignore_errors=True)
        # Remove PyRates-generated .py files from cwd
        import glob

        for f in glob.glob(f"pyrates_run_{pkg_name}_*.py"):
            os.remove(f)

    def _add_edges_from_matrix(self, circuit, network) -> None:
        """Join the nodes of *circuit* as the weight matrix of *network* states, one edge per variable the models at its two ends join (`network_operator`, `joined`), with the delays `_get_delays` reads."""
        weights = dense_matrix(network, "weight")
        if weights is None:
            return
        delays = self._get_delays(network)
        dynamics = self.build_dynamics_dict()
        nmap = self._pyrates_node_map()
        channels = {name: network_operator(dynamics[name], network)[1] for name in nmap}
        for source, sending in nmap.items():
            for target, receiving in nmap.items():
                block = np.ix_(receiving["rows"], sending["rows"])
                for sent, received in joined(channels[source][0], channels[target][1]):
                    circuit.add_edges_from_matrix(
                        source_var=f"{sending['op']}/{sent}",
                        target_var=f"{receiving['op']}/{received}",
                        source_nodes=sending["nodes"],
                        target_nodes=receiving["nodes"],
                        weight=weights[block],
                        edge_attr=None if delays is None else {"delay": delays[block]},
                        min_weight=0.0,
                    )

    def _get_delays(self, network):
        """The network's delays as this experiment integrates them (`SimulationExperiment.network_delays`), or ``None`` where no coupling it declares is delayed and for a network that states no delay and has no tract of positive length. A connection that states no delay beside others that do has none."""
        if not connections_delayed(network):
            return None
        if not network.states_delays() and not _holds_tract(getattr(network, "lengths_matrix", None)):
            return None
        return np.nan_to_num(self.experiment.network_delays())

    def _node_prefix(self, label: str) -> str:
        """What the name of a variable of the node *label* starts with in the outputs: nothing where it is the circuit's only node."""
        return "" if sum(len(info["nodes"]) for info in self._pyrates_node_map().values()) == 1 else f"{label}_"

    def _build_outputs(self) -> dict:
        """The PyRates path of every state variable of every node, under the name its column has (`_node_prefix`); the state is all PyRates records, and `_compute_outputs` adds the model's algebraic outputs."""
        return {
            f"{self._node_prefix(label)}{name}": f"{label}/{info['op']}/{PYRATES_REPL.get(name, name)}"
            for model, info in self._node_models()
            for label in info["nodes"]
            for name in model.state_variables
        }

    def _set_node_values(self, circuit) -> None:
        """Give each node of *circuit* the parameters and the initial state its declaration sets for itself (`node_parameter_arrays`, `node_initial_states`), and what it sends down a delayed edge the value of that state."""
        network = getattr(self.experiment, "network", None)
        if not getattr(network, "nodes", None):
            return
        values = {}
        for model, info in self._node_models():
            shared = np.array([*baked_opening(model, run_seed(self.experiment), self.backend, len(info["nodes"])).values()])
            openings = node_initial_states(network, model, np.tile(shared[:, None], len(network.nodes)))
            parameters = node_parameter_arrays(network, model)
            operator, _ = network_operator(model, network)
            for label, row in zip(info["nodes"], info["rows"], strict=True):
                own = {parameter: per_node[row] for parameter, per_node in parameters.items()}
                if (openings[:, row] != shared).any():
                    opening = dict(zip(model.state_variables, openings[:, row], strict=True))
                    own |= opening | sent_openings(operator, opening)
                for variable, value in own.items():
                    values[f"{label}/{info['op']}/{PYRATES_REPL.get(variable, variable)}"] = float(value)
        circuit.update_var(node_vars=values)

    def _evaluation_times(self, n_steps: int, stages: list[float], adaptive: bool) -> np.ndarray:
        """When each evaluation of the model stands on tvbo's clock, which opens the measured window at zero: those of a method whose *stages* stand that many steps after the start of theirs, or, for the *adaptive* solver, which interpolates between the steps, every step and the end of the last."""
        window = self.get_integration_info()
        starts = (np.arange(n_steps + adaptive) - window["n_transient"]) * window["dt"]
        return np.add.outer(starts, np.multiply(stages, window["dt"])).ravel()

    def _clock_inputs(self, times: np.ndarray) -> dict:
        """*times* as the input of every operator that reads the time (`CLOCK`)."""
        return {
            f"{label}/{info['op']}/{CLOCK}": times
            for model, info in self._node_models()
            if time_dependent_equations(model)
            for label in info["nodes"]
        }

    def _compute_outputs(self, result: pd.DataFrame, edges: list, inputs: dict, n_stages: int) -> pd.DataFrame:
        """*result* with a column for each algebraic output of each node, evaluated from what the run records: the states, and by them what the nodes send each other over the undelayed *edges* of the circuit, each its source, target, weight and delay in steps; the parameters; the time; and the *inputs*, of which each step holds *n_stages* rows.

        An output that reads what the run does not record, a state the caller left out of the outputs or what a delayed edge brings, is NaN, with a warning.
        """
        from sympy import lambdify

        window = self.get_integration_info()
        time = result.index.to_numpy()
        rows = (np.rint(time / window["dt"]).astype(int) + window["n_transient"]) * n_stages
        network = getattr(self.experiment, "network", None)
        nodes, arriving = {}, {}
        driven = {tuple(path.split("/")[::2]): series[rows] for path, series in inputs.items()}
        for model, info in self._node_models():
            operator, _ = network_operator(model, network)
            shared = {name: p.value for name, p in model.parameters.items() if p.value is not None}
            own = node_parameter_arrays(network, model) if getattr(network, "nodes", None) else {}
            for label, row in zip(info["nodes"], info["rows"], strict=True):
                prefix = self._node_prefix(label)
                states = {name: result[prefix + name].to_numpy() for name in model.state_variables if prefix + name in result}
                stated = {**shared, **{name: values[row] for name, values in own.items()}}
                fed = {name: driven.get((label, PYRATES_REPL.get(name, name)), value) for name, value in stated.items()}
                nodes[label] = operator, {"t": time, **fed, **states}, set(model.coupling_inputs or {})
        for source, target, weight, delay in edges:
            label, _, variable = target.split("/")
            arriving.setdefault((label, variable), []).append((*source.split("/")[::2], weight, delay))

        @functools.cache
        def value(label, name) -> tuple:
            """The variable *name* of the node *label* over the window, and the names it reads that the run does not record."""
            operator, known, received = nodes[label]
            if name in known:
                return known[name], ()
            if name in operator.state_variables:
                return np.nan, (name,)
            stated = operator.derived_variables.get(name) or operator.derived_parameters.get(name)
            if stated is not None:
                scope = operator.get_symbolic_elements()
                expression = inline_functions(parse_eq(stated.equation, local_dict=scope), function_bodies(operator))
                read = sorted(expression.free_symbols, key=str)
                values, unread = zip(*(value(label, str(symbol)) for symbol in read), strict=True) if read else ((), ())
                if unread := sum(unread, ()):
                    return np.nan, (name,) if name in received else unread
                return lambdify(read, expression, "numpy")(*values), ()
            variable = PYRATES_REPL.get(name, name)
            summed = driven.get((label, variable), 0.0)
            for sender, sent, weight, delay in arriving.get((label, variable), []):
                sent_values, unread = value(sender, _unrename_pyrates(sent))
                if delay or unread:
                    return np.nan, (name,)
                summed = summed + weight * sent_values
            return summed, ()

        for label, (operator, *_) in nodes.items():
            for output in operator.output or []:
                if output in operator.derived_variables:
                    values, unread = value(label, output)
                    if unread:
                        warnings.warn(
                            f"output {output!r} of node {label!r} is NaN: it reads {', '.join(dict.fromkeys(unread))}, which this PyRates run does not record.",
                            stacklevel=2,
                        )
                    result[self._node_prefix(label) + output] = np.broadcast_to(values, len(result))
        return result

    def _stimulus_inputs(self, times: np.ndarray) -> dict:
        """The experiment's stimuli at *times*, by the path of the variable each drives: the signal of every stimulus event (`Event.signal`) at the nodes it names, all of them where it names none, times their weights; or the experiment's `stimulation` where it declares one, at the variable its event names (`_stimulus_target_variable`)."""
        nodes = {
            row: (label, info["op"], model)
            for model, info in self._node_models()
            for label, row in zip(info["nodes"], info["rows"], strict=True)
        }
        stimulation = getattr(self.experiment, "stimulation", None)
        signals = {}
        if stimulation is not None:
            driven = [
                (
                    self._stimulus_target_variable(),
                    stimulation.execute(format="python"),
                    stimulation.regions or [0],
                    stimulation.weighting,
                )
            ]
        else:
            driven = [
                (event.name, event.signal(), event.nodes, event.weights) for event in active_stimulus_events(self.experiment)
            ]
        for variable, signal, regions, weights in driven:
            series = np.broadcast_to(np.asarray(signal(times), dtype=float), times.shape)
            for place, row in enumerate(regions or nodes):
                label, operator, model = nodes[int(row)]
                target = variable or _legacy_input_variable(model)
                if target is None:
                    raise ValueError(
                        f"No stimulus event names the variable to drive, and {model.name!r} declares no 'I_ext' to fall back on. Name the target by giving the stimulus an event whose name is the driven variable."
                    )
                path = f"{label}/{operator}/{PYRATES_REPL.get(target, target)}"
                signals[path] = signals.get(path, 0.0) + series * (weights[place] if place < len(weights or []) else 1.0)
        return signals

    def _stimulus_target_variable(self):
        """The dfun variable a stimulus drives, named by its event.

        TVBO expresses the target as the stimulus event's own *name*: `SimulationExperiment._resolve_events` lowers a declarative `target_variable` onto it, and that is where every other backend reads it. A `Stimulus` carries no target of its own, so asking one for `target_variable` yielded the `I_ext` default for every experiment ever run — addressing a variable the model need not have.
        """
        events = getattr(self.experiment, "events", None) or {}
        for key, event in events.items() if hasattr(events, "items") else []:
            if "stimul" in str(getattr(event, "event_type", "") or "").lower():
                name = getattr(event, "name", None) or key
                if name:
                    return str(name)
        return None

    def _df_to_simulation_result(self, result: pd.DataFrame) -> SimulationResult:
        """Convert PyRates pandas DataFrame result to SimulationResult."""
        import xarray as xr

        from tvbo.data.types import SimulationResult

        time = np.array(result.index)

        places = {
            f"{self._node_prefix(label)}{name}": (label, name)
            for model, info in self._node_models()
            for label in info["nodes"]
            for name in [*model.state_variables, *model.derived_variables]
        }
        places = [places.get(column) or tuple(str(column).split("/")[::2]) for column in result.columns]
        node_names = list(dict.fromkeys(node for node, _ in places))
        sv_names = list(dict.fromkeys(name for _, name in places))
        data = np.full((len(time), len(sv_names), len(node_names)), np.nan)
        for column, (node, name) in enumerate(places):
            data[:, sv_names.index(name), node_names.index(node)] = result.iloc[:, column]

        da = xr.DataArray(
            data=data,
            dims=["time", "variable", "node"],
            coords={"time": time, "variable": sv_names, "node": node_names},
        )
        return SimulationResult(data=da)
