"""Run a study's declarative ``analyses:`` and persist each as its own container.

A study reports quantities that no simulation produced — a basis decomposition of empirical maps, a spectrum, a permutation test — and reductions that span several experiments. ``SimulationStudy.analyses`` declares each as the same ``FunctionCall`` a ``Parameter.producer`` uses, and this module is what executes one: resolve its arguments (a literal ``value``, or a ``used:`` DataRef reading an experiment, another analysis, or a dataset), call it, and write the result to ``<results_root>/ana-<name>_result.h5`` beside its one YAML provenance sidecar.

That path is the container convention every consumer already resolves, so a figure layer binds an analysis exactly as it binds a run. Arrays are written through xarray untouched: an invocation that returns labelled ``DataArray``s keeps its dims and coordinates, which is what lets a grammar panel name them in an ``encoding``.

Which backend renders an analysis is declared, not assumed — ``Analysis.execution`` carries the same choice a ``SimulationExperiment`` makes. :data:`RENDERERS` maps a backend name to the renderer that runs it; a backend with no renderer raises rather than being quietly run by another.

The ``used:`` edges also order the work. :func:`schedule` splits the analyses into those that run before the experiments (an experiment may source one through a parameter) and those that run after (they read an experiment's result), each topologically ordered.
"""

from __future__ import annotations

import functools
import importlib
import logging
import numbers
import os
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from tvbo.data import dataref as _dref
from tvbo.utils import as_list, keyed_items

logger = logging.getLogger("tvbo.run")

__all__ = [
    "RENDERERS",
    "analysis_closure",
    "analysis_name",
    "argument_value",
    "container_path",
    "dependencies",
    "dependents_of",
    "render_inprocess",
    "render_tvboptim",
    "run_analyses",
    "run_analysis",
    "schedule",
    "study_analyses",
    "used_cohorts",
]


def _slot(obj: Any, name: str, default: Any = None) -> Any:
    """Attribute or mapping item ``name``, tolerating both object and dict spellings."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    value = getattr(obj, name, default)
    return default if value is None else value


def analysis_name(analysis) -> str:
    """The analysis's declared name — its container key and its identity in a ``used:``."""
    name = _slot(analysis, "name")
    if not name:
        raise ValueError(
            "A study `analyses:` entry needs a `name:` — it keys the analysis's result "
            "container and is how a figure or another analysis references it."
        )
    return str(name)


def _arg_items(arguments, kind: str = "arguments") -> list[tuple[str, Any]]:
    """``(name, Argument)`` pairs of an argument collection in either spelling (:func:`tvbo.utils.keyed_items`), each name a plain ``str`` so it can key a call and a YAML record alike."""
    return [(str(key), arg) for key, arg in keyed_items(arguments, kind)]


# --------------------------------------------------------------------------- WHERE


def container_path(name: str, results_root=None) -> Path:
    """Path an analysis named ``name`` writes, whether or not it exists yet.

    The layout itself is defined once, by :func:`tvbo.data.dataref.locate_analysis_container`; this is its write-side counterpart, which must not raise on a container that has not been produced.
    """
    return _dref.analysis_container_path(results_root, name)


# ---------------------------------------------------------------------------- order


def networks_read(analysis, source_dir=None) -> dict:
    """The networks this analysis reads a layer of through an ``iri`` (:func:`tvbo.data.dataref.names_a_network`), as ``{iri: (sidecar path, the network it declares)}`` in argument order.

    What such a network reads is what the analysis reads, so its dependencies, its cohorts and its staleness digest all go through here. *source_dir* is the study a relative ``iri`` is written against.
    """
    from tvbo.data.network_io import load_declared_network

    out: dict = {}
    for _, arg in _arg_items(_slot(analysis, "arguments")):
        used = _slot(arg, "used")
        iri = _slot(used, "iri") if used is not None else None
        if iri is None or str(iri) in out:
            continue
        path = _dref.names_a_network(used, source_dir)
        if path is not None:
            out[str(iri)] = (path, load_declared_network(path))
    return out


def network_digests(analysis, source_dir=None) -> dict:
    """A digest per network this analysis reads (:func:`networks_read`), over what changes the array it delivers: its declaration with every include expanded, and the bytes of the companion it holds its own arrays in.

    The cohorts and analyses the network reads are digested where an analysis's own are, through :func:`used_cohorts` and the dependency walk.
    """
    import hashlib
    import json

    from tvbo.utils import yaml_loader

    out: dict = {}
    for iri, (path, net) in networks_read(analysis, source_dir).items():
        digest = hashlib.sha256(json.dumps(yaml_loader.load_as_dict(str(path)), sort_keys=True, default=str).encode())
        companion = getattr(getattr(net, "_store", None), "_path", None)
        if companion is not None and Path(companion).is_file():
            with open(companion, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
        out[iri] = digest.hexdigest()[:16]
    return out


def dependencies(analysis, source_dir=None) -> dict:
    """What this analysis consumes, read off its arguments' ``used:`` edges.

    Returns ``{"experiments": {...}, "analyses": {...}}`` — the ids/names that must have run before it. A literal argument contributes nothing.

    An ``experiment:`` edge contributes BOTH the spelling the recipe used and its bare numeric id, because a recipe may write ``exp-3``, ``exp3`` or ``3`` for the same experiment while the runtime identifies it by ``{key, name, label, id}``. Keeping only the literal string makes every dotted spelling silently match nothing — an empty stale set reads exactly like a clean one.
    """
    exps: set[str] = set()
    anas: set[str] = set()
    for _, arg in _arg_items(_slot(analysis, "arguments")):
        used = _slot(arg, "used")
        if used is None:
            continue
        exp = _slot(used, "experiment")
        if exp is not None:
            exps.add(str(exp))
            eid = _dref.experiment_id(exp)
            if eid is not None:
                exps.add(eid)
        ana = _slot(used, "analysis")
        if ana is not None:
            anas.add(str(ana))
        iri = _slot(used, "iri")
        if iri is not None:
            eid = _dref.experiment_id(iri)
            if eid is not None:
                exps.add(str(eid))
    for _, net in networks_read(analysis, source_dir).values():
        anas.update(net.referenced_analyses())
        for exp in net._referenced("experiment"):
            exps.update({exp, _dref.experiment_id(exp) or exp})
    return {"experiments": exps, "analyses": anas}


def reads_outside_study(analysis) -> bool:
    """Whether a ``used:`` edge of *analysis* reads what no experiment or analysis of its study makes: a cohort, a query, or an ``iri`` that names no experiment (a network layer, a curated entity, another tree's container); the edges :func:`dependencies` reads are the others."""
    for _, arg in _arg_items(_slot(analysis, "arguments")):
        used = _slot(arg, "used")
        if used is None:
            continue
        if _slot(used, "cohort") is not None or _slot(used, "query") is not None:
            return True
        iri = _slot(used, "iri")
        if iri is not None and _dref.experiment_id(iri) is None:
            return True
    return False


def used_cohorts(analysis, datasets, source_dir=None) -> dict:
    """The cohorts this analysis reads, each as its dataset and its members in declared order.

    Membership is part of what the analysis computes: a cohort mean over 93 subjects and over 1065 are different numbers under one declaration. This is what a container's staleness digest and its provenance record take the cohort from, so editing a cohort's members marks every analysis over it as needing a re-run.
    """
    from tvbo.data.cohort import cohort_members, find_cohort

    out: dict = {}
    for _, arg in _arg_items(_slot(analysis, "arguments")):
        cohort_id = _slot(_slot(arg, "used"), "cohort")
        if cohort_id is None or str(cohort_id) in out:
            continue
        dataset, cohort = find_cohort(datasets, cohort_id)
        out[str(cohort_id)] = {
            "dataset": str(_slot(dataset, "dataset_id")),
            "members": cohort_members(dataset, cohort, source_dir),
        }
    for _, net in networks_read(analysis, source_dir).values():
        for cohort_id in net._referenced("cohort"):
            if cohort_id not in out:
                dataset, cohort = find_cohort(datasets, cohort_id)
                out[cohort_id] = {
                    "dataset": str(_slot(dataset, "dataset_id")),
                    "members": cohort_members(dataset, cohort, source_dir),
                }
    return out


def dependents_of(analyses, *, experiments=(), changed_analyses=(), source_dir=None) -> list[str]:
    """Every analysis downstream of the given experiments or analyses, in declaration order.

    An analysis container records no link back to the run it was derived from, so re-running part of a study leaves each downstream container holding the PREVIOUS run's numbers with nothing to raise. This names the set to invalidate, and it must be transitive: the second-order analyses (a landscape built from a per-cell reduction, a correlation built from that) are exactly the ones a hand-written list forgets.

    The seed is either kind of node, because both partial-run modes exist: ``--experiment`` re-runs a simulation, ``--analysis`` re-runs a derivation, and what goes stale downstream is found by the same walk over the study's own ``used:`` edges. Analyses named in ``changed_analyses`` come back in the result — a caller that just ran them drops them.
    """
    wanted = {str(e) for e in experiments}
    stale = {str(a) for a in changed_analyses}
    names = [analysis_name(a) for a in as_list(analyses)]
    deps = {n: dependencies(a, source_dir) for n, a in zip(names, as_list(analyses), strict=True)}
    changed = True
    while changed:
        changed = False
        for name in names:
            if name in stale:
                continue
            if deps[name]["experiments"] & wanted or deps[name]["analyses"] & stale:
                stale.add(name)
                changed = True
    return [n for n in names if n in stale]


def analysis_closure(analyses, names, exists, source_dir=None) -> set[str]:
    """The named analyses plus the upstream ones that have no container yet.

    The upstream counterpart of :func:`dependents_of`, and it belongs beside it: both walk the study's ``used:`` edges, and a caller that needs one usually needs the other.

    Asking for an analysis by name means asking for it to be RE-derived, so its own inputs are left alone wherever they already exist — re-running them would be the whole study, which is what asking by name is an alternative to. An input that has never been produced is different: it cannot be read, so it is pulled in, and transitively, because the first missing container's own inputs may be missing too.

    Args:
        analyses: The study's declared analyses.
        names: The names asked for.
        exists: Predicate saying whether an analysis's container is already on disk.
        source_dir: The study's directory, against which a network file an analysis reads through is found.
    """
    by_name = {analysis_name(a): a for a in as_list(analyses)}
    needed, queue = set(names), list(names)
    while queue:
        for dep in dependencies(by_name[queue.pop()], source_dir)["analyses"]:
            if dep in by_name and dep not in needed and not exists(dep):
                needed.add(dep)
                queue.append(dep)
    return needed


def _toposort(analyses, source_dir=None) -> list:
    """Analyses in dependency order, declaration order breaking every tie.

    Also enforces the two things a name-keyed container makes structural: names are unique (two analyses sharing one would overwrite each other's result), and every ``used: {analysis: …}`` names one that exists. Raises on a cycle, listing the analyses left unresolved.
    """
    items = list(analyses)
    names = [analysis_name(a) for a in items]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(
            f"study `analyses:` reuse the name(s) {duplicates} — a name keys the "
            "analysis's result container, so duplicates would overwrite each other."
        )
    known = set(names)
    reads = {analysis_name(a): dependencies(a, source_dir)["analyses"] for a in items}
    for a in items:
        missing = sorted(reads[analysis_name(a)] - known)
        if missing:
            raise KeyError(
                f"analysis {analysis_name(a)!r} sources {missing} through a `used: {{analysis: …}}`, "
                f"which this study does not declare (have {sorted(known)})."
            )

    pending = list(items)
    done: set[str] = set()
    ordered: list = []
    while pending:
        ready = [a for a in pending if reads[analysis_name(a)] <= done]
        if not ready:
            raise ValueError(
                "study `analyses:` have a circular `used:` dependency among "
                f"{sorted(analysis_name(a) for a in pending)} — an analysis cannot consume its "
                "own result, directly or through a chain."
            )
        for a in ready:
            ordered.append(a)
            done.add(analysis_name(a))
            pending.remove(a)
    return ordered


def schedule(analyses, source_dir=None) -> tuple[list, list]:
    """Split the analyses into ``(before_experiments, after_experiments)``.

    An analysis that reads an experiment result runs after the experiments, and so does everything downstream of it. The rest run first, so an experiment's own parameter can source one through a ``used:``. Each list is topologically ordered.
    """
    ordered = _toposort(analyses, source_dir)
    deferred: set[str] = set()
    for a in ordered:
        deps = dependencies(a, source_dir)
        if deps["experiments"] or (deps["analyses"] & deferred):
            deferred.add(analysis_name(a))
    before = [a for a in ordered if analysis_name(a) not in deferred]
    after = [a for a in ordered if analysis_name(a) in deferred]
    return before, after


# --------------------------------------------------------------------------- execute


def _import_attr(module: str, attr: str, name: str):
    """``module.attr``, with an error that says how a study makes its code importable."""
    if not module or not attr:
        raise ValueError(f"analysis {name!r}: needs both `module` and `name` (got module={module!r}, name={attr!r}).")
    try:
        mod = importlib.import_module(module)
    except ImportError as e:
        raise ImportError(
            f"analysis {name!r}: cannot import module {module!r} ({e}). The study's code "
            "directory is put on the path when the recipe loads — check `code_source:`, "
            "or that the module sits in `code/` beside the recipe."
        ) from e
    obj = getattr(mod, attr, None)
    if obj is None:
        raise AttributeError(f"analysis {name!r}: {module} has no {attr!r}.")
    return obj


def render_inprocess(analysis, kwargs):
    """Renderer that performs the declared invocation in this interpreter.

    ``callable:`` calls the function with the resolved arguments. ``class_call:`` instantiates the class with its ``constructor_args`` and calls the instance with the resolved arguments, so an analysis carried by a class (a fitted estimator, a stateful reduction) declares the same way a monitor does. The ``function:`` and ``equation:`` forms are refused rather than half-executed — they describe a step inside an observation pipeline, whose inputs come from a running solve, not a container.

    It imposes no array library: whatever the declared code uses is what runs. The written container is xarray either way.
    """
    name = analysis_name(analysis)

    call = _slot(analysis, "callable")
    if call is not None:
        fn = _import_attr(str(_slot(call, "module", "")), str(_slot(call, "name", "")), name)
        if not callable(fn):
            raise TypeError(f"analysis {name!r}: {_slot(call, 'name')} is not callable.")
        return fn(**kwargs)

    cls_ref = _slot(analysis, "class_call")
    if cls_ref is not None:
        cls = _import_attr(str(_slot(cls_ref, "module", "")), str(_slot(cls_ref, "name", "")), name)
        ctor = {key: _slot(a, "value") for key, a in _arg_items(_slot(cls_ref, "constructor_args"), "constructor_args")}
        return cls(**ctor)(**kwargs)

    declared = [k for k in ("function", "equation") if _slot(analysis, k) is not None]
    raise ValueError(
        f"analysis {name!r}: declares "
        + (f"only `{declared[0]}:`" if declared else "no invocation")
        + ". An analysis over saved data needs a `callable:` (module + name) or a "
        "`class_call:`; the `function:`/`equation:` forms belong to an observation "
        "pipeline, which is evaluated inside a run."
    )


def _labelled(value):
    """``(dims, array)`` for a labelled input, or ``((), value)`` for a scalar/bare array."""
    dims = tuple(getattr(value, "dims", ()) or ())
    return dims, (value.values if dims else value)


_EXPRESSION_NAMESPACES = {
    "jax": lambda: {"jnp": __import__("jax.numpy", fromlist=["numpy"])},
    "numpy": lambda: {"np": __import__("numpy"), "numpy": __import__("numpy")},
}
"""Backend name -> the module bindings its printer's output expects at call time.

A printer and the namespace its code runs in are one choice, not two: printing ``numpy.tanh`` into a scope holding only ``jnp`` compiles fine and raises ``NameError`` on the first call, so the pair is registered together and an unknown *fmt* is refused here rather than at the call site.
"""


def _expression_fn(analysis, names, constants, fmt="jax"):
    """Compile the declared ``equation:`` into a function of *names*, for backend *fmt*, with each ``(name, value)`` of *constants* bound in as its number.

    The RHS is parsed against the same vocabulary a streaming reducer uses — tvbo's array functions plus one symbol per declared argument — and printed by the *fmt* printer (:func:`_lowered`), so the one declaration lowers to whichever backend renders it. Nothing about the analysis is hard-coded here; the recipe is the data.
    """
    name = analysis_name(analysis)
    rhs = _slot(_slot(analysis, "equation"), "rhs")
    if rhs is None:
        raise ValueError(f"analysis {name!r}: `equation:` needs an `rhs`.")
    if str(fmt) not in _EXPRESSION_NAMESPACES:
        raise ValueError(
            f"analysis {name!r}: no expression namespace registered for {fmt!r} "
            f"(known: {sorted(_EXPRESSION_NAMESPACES)}). Register the printer's module "
            "bindings alongside it, or render the analysis on a backend that is."
        )
    return _lowered(str(rhs), tuple(names), str(fmt), tuple(constants))


@functools.lru_cache(maxsize=256)
def _lowered(rhs: str, names: tuple[str, ...], fmt: str, constants: tuple[tuple[str, int], ...]):
    """``(function, source, expression)`` of the expression *rhs* over *names*, printed for *fmt*, with each ``(name, value)`` of *constants* bound in as its integer, as an observation step binds a literal argument.

    One function object per expression and constants, so ``jax.jit``, whose trace and compile cache is keyed on it, compiles an analysis on one device once however many cells of a sweep call it with new values of its traced arguments (:func:`_jitted`); a new value of a constant is a new program.
    """
    import sympy as sp

    from tvbo.codegen.code import get_printer
    from tvbo.parse.expression import ARRAY_FUNCTIONS, array_syntax

    vocab = {**ARRAY_FUNCTIONS, "pi": sp.pi, **{n: sp.Symbol(n) for n in names}, **{n: sp.Integer(v) for n, v in constants}}
    expr = sp.sympify(array_syntax(rhs), locals=vocab)
    src = get_printer(fmt).doprint(expr)
    ns: dict = {}
    exec(f"def _analysis({', '.join(names)}):\n    return {src}\n", _EXPRESSION_NAMESPACES[fmt](), ns)
    return ns["_analysis"], src, expr


@functools.lru_cache(maxsize=256)
def _jitted(fn, in_axes: tuple | None):
    """*fn* under ``jax.jit``, mapped over *in_axes* with ``jax.vmap`` when given: one wrapper per function and mapping, so its compiled executable is reused by every call with the same shapes. Bounded, since each entry holds its executables for as long as it is cached."""
    import jax

    return jax.jit(jax.vmap(fn, in_axes=in_axes) if in_axes is not None else fn)


def _aligned(value, arg_dims, dims, mapped):
    """``(array, is_mapped)`` — one argument laid out on the expression's own axis order.

    An elementwise expression combines its arguments positionally once they are arrays, but the containers they come from are keyed, so two inputs may carry the same axes in different orders — ``(node, time)`` and ``(time, node)`` are the same data. Ordering each argument by *dims* is what makes the expression mean what it reads as; without it numpy pairs the axes by position and silently multiplies node against time whenever the lengths happen to agree.

    An axis an argument does not carry becomes a length-1 axis in the right place rather than being left to numpy's right-alignment, which would land a per-node vector on the time axis of a ``(node, time)`` result.
    """
    import numpy as np

    order = tuple(d for d in dims if d in arg_dims)
    is_mapped = bool(mapped) and mapped in arg_dims
    arr = np.asarray(value.transpose(*order).values)
    inner = dims[1:] if mapped else dims
    rest = order[1:] if is_mapped else order
    if rest != inner:
        idx = ((slice(None),) if is_mapped else ()) + tuple(slice(None) if d in rest else None for d in inner)
        arr = arr[idx]
    return arr, is_mapped


def _is_integer(value) -> bool:
    """Whether *value* is an integer literal, a ``bool`` not counting as one."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def cell_value(declared, value):
    """*value*, a cell's value as an exploration axis or a ``--pin`` gives it, as the argument declared with the literal *declared* takes it: a whole number as an integer where *declared* is one, since an axis reads every value as a float and an integer argument is bound into the program (:func:`render_tvboptim`), and anything else unchanged."""
    if _is_integer(declared) and isinstance(value, numbers.Real) and float(value).is_integer():
        return int(value)
    return value


def _lane_dims(value, lane) -> tuple | None:
    """The axes *value* carries inside one lane of the map: the *lane* axes :func:`_aligned` lays a labelled argument out on, none for a scalar, and unknown for a bare array."""
    import numpy as np

    if _labelled(value)[0]:
        return lane
    return () if np.ndim(value) == 0 else None


def _elementwise_dims(kwargs, mapped) -> tuple:
    """Axis names an elementwise expression over *kwargs* produces, mapped axis first.

    Order is first-mention across the labelled inputs, which is what makes the derivation reproducible from the recipe rather than from any one input's storage layout.
    """
    order: list = []
    for value in kwargs.values():
        for d in _labelled(value)[0]:
            if d not in order:
                order.append(d)
    if mapped and mapped not in order:
        raise ValueError(
            f"`apply_on_dimension: {mapped}` names an axis no argument carries "
            f"(they carry {order}). The mapped axis must exist on at least one input."
        )
    rest = [d for d in order if d != mapped]
    return tuple(([mapped] if mapped else []) + rest)


def _pin_accelerator(execution) -> None:
    """Pin JAX to the declared ``execution.accelerator``, or say why it could not be.

    Effective only before JAX initialises, which is why it is attempted here rather than at import: an analyses-only run touches JAX for the first time in this renderer, so the declaration still lands. Once JAX is up the platform is fixed for the process and the declaration cannot be honoured retroactively — that is reported, not silently dropped, because the analysis then ran somewhere it did not ask for.
    """
    from tvbo.templates.tvboptim.utils import jax_platform

    declared = str(_slot(execution, "accelerator", "auto") or "auto").strip().lower()
    if declared == "auto":
        return
    if "jax" not in sys.modules:
        os.environ.setdefault("JAX_PLATFORMS", jax_platform(declared))
        return

    import jax

    live = {str(getattr(d, "platform", "")).lower() for d in jax.devices()}
    if declared not in live:
        logger.warning(
            "execution.accelerator=%r cannot be applied: JAX is already initialised on %s. "
            "The platform is process-wide and fixed at first import — set JAX_PLATFORMS=%s "
            "in the environment to run this analysis on %s.",
            declared,
            sorted(live) or ["an unknown platform"],
            jax_platform(declared),
            declared,
        )


def _declared_precision(execution):
    """``(dtype, context)`` for the declared ``execution.precision``: the floating type the arguments are cast to and a context in which JAX computes at it.

    JAX computes in 32 bits unless told otherwise and keeps a 32-bit input 32-bit even then, so honouring the declaration takes both. An ``execution`` block that names no precision takes the schema's default, ``float64``; only an analysis with no ``execution`` block at all keeps its arguments' stored type and JAX's process setting.
    """
    import contextlib

    import numpy as np

    declared = _slot(execution, "precision")
    declared = str(getattr(declared, "text", declared) or "").strip().lower()
    if not declared:
        return None, contextlib.nullcontext()
    from tvbo.utils.jax_precision import enable_x64

    dtype = np.dtype(declared)
    return dtype, enable_x64(dtype.itemsize == 8)


def _device_plan(analysis, n_items, per_lane_bytes):
    """``(n_pmap, n_vmap)`` for the mapped axis — how many shards, how wide each batch.

    ``n_workers`` is the shard count, exactly as it is for an experiment: the devices the mapped axis spreads across. It is clamped to the devices that actually exist (and to the item count), and a shortfall is logged rather than raised — a recipe declaring 8 shards must still run on a one-device laptop, just not silently as if it had 8. ``batch_size`` is the per-device vmap width; unset means ``auto``, which resolves against the same per-cell memory budget an exploration's ``n_parallel: auto`` uses. The live batch is ``n_pmap x n_vmap`` lanes in whatever RAM those devices share, which is what :func:`shared_ram_device_count` accounts for on host-replicated CPU devices.
    """
    import jax

    from tvbo.templates.tvboptim.callbacks import resolve_n_vmap, shared_ram_device_count

    execution = _slot(analysis, "execution")
    workers = max(1, int(_slot(execution, "n_workers", 1) or 1))
    n_pmap = max(1, min(workers, jax.local_device_count(), int(n_items)))
    if workers > n_pmap:
        logger.warning(
            "analysis %r declares execution.n_workers=%d but only %d device(s) and %d item(s) "
            "are available; sharding the %r axis %d ways.",
            analysis_name(analysis),
            workers,
            jax.local_device_count(),
            int(n_items),
            str(_slot(analysis, "apply_on_dimension")),
            n_pmap,
        )
    per_shard = -(-int(n_items) // n_pmap)
    spec = _slot(execution, "batch_size") or "auto"
    n_vmap = resolve_n_vmap(spec, per_shard, per_lane_bytes, n_pmap=shared_ram_device_count())
    return n_pmap, max(1, min(int(n_vmap), per_shard))


def _map_over(analysis, fn, names, args, in_axes, mapped):
    """Evaluate *fn* over every element of the mapped axis, honouring ``execution``.

    One device by default (``jax.vmap`` under ``jit``). When the analysis declares ``n_workers`` or ``batch_size``, the axis instead runs through tvboptim's own :class:`ParallelExecution` — the pmap-of-``lax.map`` an experiment's grid runs on — so a cohort-sized analysis spreads across devices and chunks within one instead of holding every lane at once. Reusing that path rather than re-deriving it is what keeps the padding, shard reshape and trim identical to an experiment's.

    Parallelism is declared, never inferred: an analysis with no ``execution`` block takes the single-device path and produces the same array it always did. Only that path reuses one compiled executable across calls (:func:`_jitted`); a ``ParallelExecution`` compiles for each call, so each cell of a sweep compiles anew there.
    """
    import numpy as np

    execution = _slot(analysis, "execution")
    workers = max(1, int(_slot(execution, "n_workers", 1) or 1))
    batch = _slot(execution, "batch_size")

    if not mapped or (workers <= 1 and batch is None):
        if not mapped and (workers > 1 or batch is not None):
            logger.warning(
                "analysis %r declares execution.n_workers/batch_size but no "
                "`apply_on_dimension:` — there is no axis to shard, so the expression "
                "is evaluated whole.",
                analysis_name(analysis),
            )
        return np.asarray(_jitted(fn, tuple(in_axes) if mapped else None)(*args))

    from tvboptim.execution import ParallelExecution
    from tvboptim.types.spaces import DataAxis, Space

    from tvbo.templates.tvboptim.callbacks import estimate_per_cell_bytes

    n_items = int(args[in_axes.index(0)].shape[0])
    lane = tuple(a[0] if ax == 0 else a for a, ax in zip(args, in_axes, strict=True))
    per_lane = estimate_per_cell_bytes(lambda one: fn(*one), lane) if batch is None else None
    n_pmap, n_vmap = _device_plan(analysis, n_items, per_lane)

    space = Space(
        {n: (DataAxis(a) if ax == 0 else a) for n, a, ax in zip(names, args, in_axes, strict=True)},
        mode="zip",
    )
    logger.debug(
        "analysis %r: %d %r lanes over n_pmap=%d x n_vmap=%d (per-lane %s B)",
        analysis_name(analysis),
        n_items,
        mapped,
        n_pmap,
        n_vmap,
        per_lane,
    )
    result = ParallelExecution(
        lambda lane_state: fn(**{n: lane_state[n] for n in names}),
        space,
        n_vmap=n_vmap,
        n_pmap=n_pmap,
    ).run()
    sharded = np.asarray(result.results)
    return sharded.reshape((-1,) + sharded.shape[2:])[:n_items]


def render_tvboptim(analysis, kwargs):
    """Renderer that lowers a declarative ``equation:`` analysis to JAX and vmaps it.

    This is the metadata-native form: instead of pointing at arbitrary ``code/`` Python, the analysis states an expression over its named arguments and the axis to map it over, and tvbo emits the realization — so the framework, not the study, owns the parallelism. ``apply_on_dimension`` becomes a ``jax.vmap`` over that axis of every argument carrying it (arguments without it are broadcast, not copied per element), and ``aggregate`` reduces a named axis of the result.

    Output axes are followed by name through the expression (:func:`tvbo.codegen.dims.expression_dims`): ``apply_on_dimension`` first, then the axes the expression leaves, minus ``aggregate.over``, so a primitive that names what it keeps, as ``welch`` puts ``frequency`` in place of the leading axis, needs no help. An expression whose axes cannot be followed is read as ELEMENTWISE over the inputs' axes. Either is cross-checked against the result's rank, never read off its shape, and an expression that reshapes or reduces on its own (an outer product, a correlation) fails that check and must declare ``dims:``, which is honoured as written.

    An integer literal argument is a compile-time constant, bound into the expression as its number as an observation step binds a literal, since it may set the shape of the result (``WelchPSD``'s segment and FFT lengths), which a traced value cannot. Every other argument is traced, so the cells of a sweep over a float share one compiled kernel.

    How that map is spread is declared too. By default it is one ``jit``-ed vmap on one device; ``execution.n_workers`` shards the mapped axis across devices and ``execution.batch_size`` bounds how many lanes are live per device, both through the same tvboptim machinery an experiment's grid uses (see :func:`_map_over`).
    ``execution.accelerator`` pins the platform when JAX has not yet initialised.

    Host-only work stays host-only: a sparse eigensolve, a CIFTI read or a spin-permutation generator is not JAX-expressible and belongs on the ``inprocess`` renderer. This renderer refuses a ``callable:``/``class_call:`` analysis rather than silently jitting code that was never written to be traced.
    """
    import numpy as np
    import xarray as xr

    from tvbo.codegen.dims import expression_coords, expression_dims

    name = analysis_name(analysis)
    if _slot(analysis, "equation") is None:
        raise ValueError(
            f"analysis {name!r}: `execution.backend: tvboptim` renders the declarative "
            "`equation:` form. A `callable:` analysis is arbitrary Python, which this "
            "renderer will not trace — declare an `equation:`, or render it `inprocess`."
        )

    constants = {key: int(v) for key, v in kwargs.items() if _is_integer(v)}
    names = [key for key in kwargs if key not in constants]
    _pin_accelerator(_slot(analysis, "execution"))
    fn, src, expr = _expression_fn(analysis, names, tuple(constants.items()))
    mapped = _slot(analysis, "apply_on_dimension")
    mapped = str(mapped) if mapped else None  # as the container names it: a swept parameter by its whole path

    agg = _slot(analysis, "aggregate")
    over = _slot(agg, "over")
    over = str(over).split(".")[-1] if over else None
    frame = _elementwise_dims(kwargs, mapped)
    lane = frame[1:] if mapped else frame
    followed = expression_dims(expr, {key: _lane_dims(kwargs[key], lane) for key in names})
    dims = frame if followed is None else ((mapped,) if mapped else ()) + followed
    if over and over not in dims:
        raise ValueError(
            f"analysis {name!r}: `aggregate.over: {over}` names an axis the "
            f"expression does not produce (it produces {list(dims)})."
        )

    precision, at_precision = _declared_precision(_slot(analysis, "execution"))
    in_axes, args = [], []
    for key in names:
        arg_dims, array = _labelled(kwargs[key])
        if not arg_dims:
            scalar = np.asarray(array)
            if precision is not None and scalar.dtype.kind == "f":
                scalar = scalar.astype(precision, copy=False)
            in_axes.append(None)
            args.append(scalar)
            continue
        arr, is_mapped = _aligned(kwargs[key], arg_dims, frame, mapped)
        if precision is not None and arr.dtype.kind == "f":
            arr = arr.astype(precision, copy=False)
        in_axes.append(0 if is_mapped else None)
        args.append(arr)

    with at_precision:
        produced = _map_over(analysis, fn, names, args, in_axes, mapped)

    if over:
        how = str(_slot(agg, "type", "mean")).split(".")[-1]
        if how != "none":
            produced = getattr(np, how)(produced, axis=dims.index(over))
            dims = tuple(d for d in dims if d != over)

    declared = _slot(analysis, "dims")
    if declared:
        dims = tuple(str(d) for d in declared)
    elif np.ndim(produced) == 0:
        dims = ()  # an expression that reduces every axis leaves none to name, and an empty `dims:` cannot be told from an absent one
    if produced.ndim != len(dims):
        raise ValueError(
            f"analysis {name!r}: the expression returned a rank-{produced.ndim} result "
            f"where its declaration implies {len(dims)} axes {list(dims)}. Axis names are "
            "declared, never read off a shape — if the expression reshapes or reduces on "
            f"its own, name the output axes with `dims:`. Lowered expression: {src}"
        )

    coords = {}
    for key in names:
        value = kwargs[key]
        for d in _labelled(value)[0]:
            if d in dims and d not in coords and d in getattr(value, "coords", {}):
                coords[d] = value.coords[d].values
    literals = {
        key: kwargs[key] for key in names if isinstance(kwargs[key], numbers.Real) and not isinstance(kwargs[key], bool)
    }
    for d, along in expression_coords(expr, literals).items():
        if d in dims and d not in coords and len(along) == produced.shape[dims.index(d)]:
            coords[d] = along  # an axis the expression makes, such as welch's frequencies, at the values it lies on
    return xr.DataArray(produced, dims=list(dims), coords=coords)


RENDERERS = {"inprocess": render_inprocess, "tvboptim": render_tvboptim}
"""Backend name -> renderer ``fn(analysis, kwargs) -> produced``.

``Analysis.execution.backend`` selects one, exactly as it selects an experiment's engine. A backend that renders experiments does not automatically render analyses: this registry is what makes the difference explicit, so an unrendered backend raises instead of being silently run by another.
"""

_DEFAULT_RENDERER = "inprocess"


def _render(analysis, kwargs):
    """Dispatch the declared invocation to the renderer its ``execution.backend`` names."""
    backend = _slot(_slot(analysis, "execution"), "backend")
    key = str(backend).lower() if backend else _DEFAULT_RENDERER
    renderer = RENDERERS.get(key)
    if renderer is None:
        raise NotImplementedError(
            f"analysis {analysis_name(analysis)!r} declares `execution.backend: {backend}`, which "
            f"has no analysis renderer (have {sorted(RENDERERS)}). An analysis is not run "
            "by a different backend than the one it asks for — either register a renderer "
            "for it or declare one that exists."
        )
    return renderer(analysis, kwargs)


def argument_value(arg, where: str, **refs):
    """One declared argument's value: its literal ``value`` as written, or the labelled array its ``used:`` reference names (:func:`tvbo.data.dataref.resolve_dataref`, given *refs*).

    The one reading of an argument that an analysis and a parameter producer share, *where* naming the argument when it declares both or its container cannot be found.
    """
    used = _slot(arg, "used")
    value = _slot(arg, "value")
    if used is not None and value is not None:
        raise ValueError(
            f"{where}: `value` and `used` are mutually exclusive — an argument is either a literal or a sourced array."
        )
    if used is None:
        return value
    try:
        return _dref.resolve_dataref(used, **refs)
    except (FileNotFoundError, _dref.AmbiguousContainerError) as e:
        raise type(e)(f"{where}: {e}") from e


def _kwargs_of(analysis, results_root, datasets=None, source_dir=None) -> dict:
    """The analysis's arguments as kwargs — literals as written, ``used:`` refs resolved (:func:`argument_value`).

    A sourced argument arrives as a labelled ``xarray.DataArray`` (sliced by :func:`tvbo.data.dataref.resolve_dataref`), never a bare positional array, so the callable selects by name. It arrives in its source's node order, a ``reconcile: by_label`` one included, which :func:`_on_one_node_order` lays out with the analysis's other ``by_label`` arguments. *datasets* are the study's, where a ``cohort`` reference finds its members, and *source_dir* resolves a relative ``bids_root``.
    """
    name = analysis_name(analysis)
    refs = {"results_root": results_root, "datasets": datasets, "source_dir": source_dir, "reconcile": False}
    return {
        key: argument_value(arg, f"analysis {name!r}, argument {key!r}", **refs)
        for key, arg in _arg_items(_slot(analysis, "arguments"))
    }


def _on_one_node_order(analysis, kwargs: dict) -> tuple[dict, dict]:
    """*kwargs*, the analysis's arguments (:func:`_kwargs_of`), with its ``reconcile: by_label`` ones laid out on one node order by label (:func:`tvbo.data.dataref.reconcile_by_label`), and, where they had to move onto it, that order keyed by the name of each node axis they carry, else an empty mapping.

    Their node axes are :func:`tvbo.data.dataref.node_axes`, and labels are matched as written, there being no network whose aliases they could go through. The order is the one all those axes carry when they carry one, and then nothing moves, else their labels sorted, so it never depends on the order the arguments are declared in. Refused, naming the analysis and the argument: a ``by_label`` argument that is the analysis's only one, which has nothing to be laid out against; one with no labelled axis; one with an axis that carries no coordinate (a node axis beside a labelled ``band``, the unlabelled half of a matrix), since ``by_label`` promises keyed alignment and such an axis can only be paired by position; one that lacks a label another carries; and, once the ``by_label`` arguments move, any other argument with an axis of the order's length (a mask, a per-node literal), which would stay in its own order and be paired with them by position.
    """
    import numpy as np

    arguments = _arg_items(_slot(analysis, "arguments"))
    by_label = [key for key, arg in arguments if _dref.reconcile_mode(_slot(arg, "used")) == "by_label"]
    if not by_label:
        return kwargs, {}
    where = f"analysis {analysis_name(analysis)!r}"
    if len(by_label) == 1:
        raise ValueError(
            f"{where}, argument {by_label[0]!r}: `reconcile: by_label` lays an analysis's arguments out on one node order, matched by label, and no other argument of it declares it, so there is nothing to lay this one against. Declare it on each argument this one is matched with, or drop it."
        )
    labels = {key: {tuple(map(str, kwargs[key].coords[d].values)) for d in _dref.node_axes(kwargs[key])} for key in by_label}
    bare = sorted(key for key, axes in labels.items() if not axes)
    if bare:
        raise ValueError(
            f"{where}, argument {', '.join(map(repr, bare))}: `reconcile: by_label` matches nodes by label, and it carries no axis labelled with names."
        )
    for key in by_label:
        bare_axes = [d for d in kwargs[key].dims if d not in kwargs[key].coords]
        if bare_axes:
            raise ValueError(
                f"{where}, argument {key!r}: `reconcile: by_label` aligns its axes by key, and its axis {', '.join(map(repr, bare_axes))} carries no coordinate, so it could only be paired by position. Give that axis a coordinate (the node names, or numbers on an axis that holds no nodes), or select it away with `sel`."
            )
    orders = set().union(*labels.values())
    order = list(next(iter(orders))) if len(orders) == 1 else sorted(set().union(*orders))
    if len(orders) == 1:
        return kwargs, {}
    others = {key: value for key, value in kwargs.items() if key not in by_label}
    for key, value in others.items():
        shape = value.shape if hasattr(value, "shape") else np.asarray(_plain(value), dtype=object).shape
        if len(order) in shape:
            raise ValueError(
                f"{where}, argument {key!r}: the `reconcile: by_label` arguments {', '.join(map(repr, by_label))} are laid out on one node order of {len(order)} labels, sorted, and this argument has an axis of that length without declaring `reconcile: by_label`, so it stays in its own order and would be paired with them by position. Declare it through `used:` with `reconcile: by_label` as they are, or give it no axis of {len(order)} entries."
            )
    laid_out = {key: _dref.reconcile_by_label(kwargs[key], {}, order, what=f"{where}, argument {key!r}") for key in by_label}
    return {**kwargs, **laid_out}, {d: order for da in laid_out.values() for d in _dref.node_axes(da)}


def _as_dataset(name: str, produced, dims=None, node_coords=None):
    """The callable's return as an xarray ``Dataset`` of ``observation__<key>`` variables.

    A mapping contributes one variable per key; a ``Dataset`` keeps its own variable names; a ``DataFrame`` contributes one variable per COLUMN, all sharing a single row dimension, so a table survives the round trip as a table rather than as an unlabelled block; anything else is a single array keyed by the analysis name. A labelled ``DataArray`` passes through with its dims and coordinates intact — that fidelity is the point, since a figure's ``encoding`` names them. An unlabelled array that is the analysis's only output takes the analysis's declared *dims*, and raises when its rank contradicts them; one that declares nothing is named ``<key>_d<i>``.

    *node_coords* is the order the analysis's ``by_label`` arguments were moved onto, keyed by the name of each node axis they carry (:func:`_on_one_node_order`), so a returned axis of its length that carries no coordinate holds nodes in an order nothing else records. Such an axis named like one of those node axes takes the order as its coordinate, keyed by name, never by length; one under any other name is refused, naming it, so an axis that only shares the node count is never labelled with nodes, and so is a coordinate-less axis named like a node axis whose length is not the order's.
    """
    import numpy as np
    import xarray as xr

    row_dim, row_index = None, None
    if isinstance(produced, xr.Dataset):
        items = list(produced.data_vars.items())
    elif _is_dataframe(produced):
        row_dim, row_index = f"{name}_row", _row_labels(produced)
        columns = [str(c) for c in produced.columns]
        if len(set(columns)) != len(columns):
            raise ValueError(
                f"analysis {name!r}: the returned table has repeated column names "
                f"({sorted({c for c in columns if columns.count(c) > 1})}) — one column is "
                "one stored array, so a repeat would silently keep only the last."
            )
        items = [(str(c), produced[c].to_numpy()) for c in produced.columns]
    elif isinstance(produced, Mapping):
        items = list(produced.items())
    else:
        items = [(name, produced)]

    dims = [str(d) for d in dims or ()] if len(items) == 1 else []
    data_vars = {}
    for key, value in items:
        key = str(key)
        if isinstance(value, xr.DataArray):
            da = value
        else:
            arr = np.asarray(value)
            if arr.dtype == object:
                arr = _strings_or_raise(name, key, arr)
            if arr.ndim == 0:
                da = xr.DataArray(arr)
            elif row_dim is not None and arr.ndim == 1:
                da = xr.DataArray(arr, dims=[row_dim])
            elif dims:
                if arr.ndim != len(dims):
                    raise ValueError(
                        f"analysis {name!r} declares dims {dims} but its output {key!r} has rank {arr.ndim} "
                        f"with shape {arr.shape}. Correct the analysis's `dims:` to the shape its callable returns."
                    )
                da = xr.DataArray(arr, dims=dims)
            else:
                da = xr.DataArray(arr, dims=[f"{key}_d{i}" for i in range(arr.ndim)])
        data_vars[f"observation__{key}"] = da.rename(f"observation__{key}")
    if not data_vars:
        raise ValueError(f"analysis {name!r}: the callable returned nothing to persist.")
    coords = {row_dim: row_index} if row_index is not None else None
    ds = xr.Dataset(data_vars, coords=coords)
    if not node_coords:
        return ds
    n = len(next(iter(node_coords.values())))
    bare = {d: size for d, size in ds.sizes.items() if d not in ds.coords and (size == n or d in node_coords)}
    misnamed = sorted(str(d) for d in bare if d not in node_coords)
    if misnamed:
        raise ValueError(
            f"analysis {name!r}: its `reconcile: by_label` arguments were laid out on one node order of {n} labels, sorted, and its return has axis {', '.join(map(repr, misnamed))} of that length with no coordinate, so it would be stored in that order with nothing to say which node is which. "
            f"Return it labelled, or name that axis {' or '.join(map(repr, sorted(node_coords)))}, the node axis of the `by_label` arguments, to take the order."
        )
    misfit = next((d for d, size in bare.items() if size != n), None)
    if misfit is not None:
        outputs = sorted(str(key)[len("observation__") :] for key, da in ds.data_vars.items() if misfit in da.dims)
        raise ValueError(
            f"analysis {name!r}, output {', '.join(map(repr, outputs))}: its axis {str(misfit)!r} is named like the node axis of the `reconcile: by_label` arguments and has {bare[misfit]} entries with no coordinate, where their node order has {n} labels, so the order cannot label it. "
            "Return it labelled, or give that axis another name."
        )
    return ds.assign_coords({d: node_coords[d] for d in bare})


def _is_dataframe(obj) -> bool:
    """True for a pandas DataFrame, without importing pandas to ask."""
    return type(obj).__name__ == "DataFrame" and hasattr(obj, "columns") and hasattr(obj, "to_numpy")


def _row_labels(frame):
    """A table's index as a coordinate, or ``None`` where it is the plain 0..n-1 counter.

    A table keyed by region, parameter or condition carries its keys in the index; dropping it stores the columns without the names that say which row is which.
    """
    import numpy as np

    idx = np.asarray(frame.index.to_numpy())
    if idx.dtype.kind in "iu" and np.array_equal(idx, np.arange(len(idx))):
        return None
    return idx.astype(str) if idx.dtype == object else idx


def _strings_or_raise(name: str, key: str, arr):
    """An object array of strings becomes a string array; anything else is not storable."""
    flat = arr.ravel()
    if all(isinstance(v, str) for v in flat):  # vacuously true for an empty column, which is storable
        return arr.astype(str)
    raise TypeError(
        f"analysis {name!r}: output {key!r} is not numeric (dtype=object). "
        "Return arrays, DataArrays, strings, or scalars — a result container holds "
        "labelled numeric arrays."
    )


def _plain(value):
    """A declared literal as plain Python, with every string key spelled as `str`. Recursive because the nesting is: a mapping of mappings is one declaration, not two."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _invocation_record(analysis, call, cls_ref, invoked) -> dict:
    """What the analysis invoked, as its sidecar states it: the ``equation`` with its mapped and aggregated axes for the declarative form, else the ``callable`` or ``class_call`` by module and name."""
    equation = _slot(analysis, "equation")
    if call is None and cls_ref is None and equation is not None:
        aggregate = _slot(analysis, "aggregate")
        mapped = _slot(analysis, "apply_on_dimension")
        return {
            "equation": {"rhs": str(_slot(equation, "rhs"))},
            **({"apply_on_dimension": str(mapped)} if mapped else {}),
            **(
                {"aggregate": {"over": str(_slot(aggregate, "over")), "type": str(_slot(aggregate, "type", "mean"))}}
                if aggregate is not None
                else {}
            ),
        }
    key = "class_call" if call is None and cls_ref is not None else "callable"
    return {key: {"module": _slot(invoked, "module"), "name": _slot(invoked, "name")}}


def _provenance(analysis, produced_keys: Iterable[str], cohorts: Mapping | None = None) -> dict:
    """The sidecar record: what was called, with what, producing which arrays, over which *cohorts* (:func:`used_cohorts`)."""
    call = _slot(analysis, "callable")
    args = {}
    for key, arg in _arg_items(_slot(analysis, "arguments")):
        used = _slot(arg, "used")
        if used is None:
            args[key] = {"value": _plain(_slot(arg, "value"))}
            continue
        ref = {k: _slot(used, k) for k in ("experiment", "analysis", "cohort", "iri", "output", "transform")}
        query = _slot(used, "query")
        if query is not None:
            from tvbo.data.cohort import query_entities

            ents, suffix = query_entities(query)
            ref["query"] = {**ents, **({"suffix": suffix} if suffix else {})}
        args[key] = {"used": {k: v for k, v in ref.items() if v is not None}}
    cls_ref = _slot(analysis, "class_call")
    invoked = call if call is not None else cls_ref
    backend = _slot(_slot(analysis, "execution"), "backend") or _DEFAULT_RENDERER
    return {
        "name": analysis_name(analysis),
        "label": _slot(analysis, "label"),
        "description": _slot(analysis, "description"),
        **_invocation_record(analysis, call, cls_ref, invoked),
        "backend": str(backend),
        "arguments": args,
        "outputs": sorted(str(k) for k in produced_keys),
        **(
            {"cohorts": {cid: {"dataset": c["dataset"], "n_members": len(c["members"])} for cid, c in cohorts.items()}}
            if cohorts
            else {}
        ),
    }


def swept_axes(analysis) -> list:
    """The axes *analysis* sweeps (:func:`tvbo.run.workflow.extract_axes`, the experiment's own reader), each checked to hold one of its declared literal arguments as ``arguments.<name>``.

    Raises:
        ValueError: An axis in another scope, one on an argument the analysis does not declare, one on an argument it reads through ``used:``, one with no values declared, or more than one exploration, whose cells no one container could hold.
    """
    from tvbo.run.workflow import extract_axes

    name = analysis_name(analysis)
    if len(as_list(_slot(analysis, "explorations"))) > 1:
        raise ValueError(
            f"analysis {name!r} declares more than one exploration; it writes one container, so its axes belong in one exploration's `space`."
        )
    arguments = dict(_arg_items(_slot(analysis, "arguments")))
    axes = extract_axes(analysis)
    for axis in axes:
        scope, _, argument = axis.parameter.partition(".")
        where = f"analysis {name!r} sweeps {axis.parameter!r}"
        if scope != "arguments" or not argument:
            raise ValueError(f"{where}, but an analysis sweeps its own arguments only, each written `arguments.<name>`.")
        if argument not in arguments:
            raise ValueError(
                f"{where}, an argument it does not declare. Declare `{argument}` under `arguments:` with the value an unswept run takes."
            )
        if _slot(arguments[argument], "used") is not None:
            raise ValueError(
                f"{where}, and that argument reads its value through `used:`, where a sweep sets its literal `value`."
            )
        if axis.runtime_sized or not axis.values:
            raise ValueError(
                f"{where} over no values it declares (a `builder`, `element_domains` or no domain); list them in `explored_values` or give it a `domain`."
            )
    return axes


def _evaluate(analysis, kwargs, node_coords):
    """One invocation of *analysis* on *kwargs*, already on one node order (:func:`_on_one_node_order`, which gave *node_coords*), as the ``Dataset`` its container holds (:func:`_as_dataset`)."""
    return _as_dataset(analysis_name(analysis), _render(analysis, kwargs), _slot(analysis, "dims"), node_coords)


def _on_one_grid(cells, name: str, swept) -> None:
    """Refuse the cells of a sweep over *swept* when two of them hold an axis they share at different values, such as the frequencies of spectra swept over their FFT length, since no one grid holds both and aligning them would fill each cell's gaps with NaN."""
    first = cells[0].indexes
    for cell in cells[1:]:
        for dim, index in cell.indexes.items():
            if dim in first and not index.equals(first[dim]):
                raise ValueError(
                    f"analysis {name!r}: the cells of its sweep over {', '.join(map(repr, swept))} hold {dim!r} at different values ({len(first[dim])} and {len(index)} of them), so they cannot be laid on one grid."
                )


def _sweep(analysis, axes, kwargs, node_coords):
    """*analysis* evaluated at every cell of its sweep *axes* (:func:`swept_axes`), each cell's arguments set to its point in the type each declares (:func:`cell_value`), laid out by value.

    The exploration's ``mode`` makes the cells: ``product`` the full grid, its dims the axes in declaration order, each holding its values in the order declared (:func:`tvbo.data.types.point_grid`, the layout of an experiment's grid); ``zip`` the paired values on one ``point`` dim with each axis's value as a coordinate on it.
    """
    import itertools

    import xarray as xr

    from tvbo.data.types import point_grid

    name = analysis_name(analysis)
    mode = str(_slot(as_list(_slot(analysis, "explorations"))[0], "mode", "product"))
    dims = [axis.name for axis in axes]
    values = [list(axis.values) for axis in axes]
    if mode == "zip":
        if len({len(v) for v in values}) > 1:
            raise ValueError(
                f"analysis {name!r} zips axes of different lengths ({', '.join(f'{d}: {len(v)}' for d, v in zip(dims, values, strict=True))}); a zip pairs one value of each."
            )
        points = list(zip(*values, strict=True))
    elif mode == "product":
        repeated = [d for d, v in zip(dims, values, strict=True) if len(set(v)) < len(v)]
        if repeated:
            raise ValueError(
                f"analysis {name!r} lists a value twice on axis {', '.join(map(repr, repeated))}; a grid keyed by value holds each value once."
            )
        points = list(itertools.product(*values))
    else:
        raise ValueError(f"analysis {name!r}: exploration mode {mode!r} is neither 'product' nor 'zip'.")
    arguments = [axis.parameter.partition(".")[2] for axis in axes]
    cells = []
    for point in points:
        cell = _evaluate(
            analysis, {**kwargs, **{a: cell_value(kwargs[a], v) for a, v in zip(arguments, point, strict=True)}}, node_coords
        )
        clash = sorted({*dims, "point"} & set(map(str, cell.dims)))
        if clash:
            raise ValueError(
                f"analysis {name!r} returns an axis named {', '.join(map(repr, clash))}, a name its sweep lays the cells on; rename it."
            )
        cells.append(cell)
    _on_one_grid(cells, name, dims)
    # On the point dim even where every cell holds one value, which concat would otherwise keep as a scalar.
    swept = xr.concat(cells, dim="point").assign_coords(
        {d: ("point", list(column)) for d, column in zip(dims, zip(*points, strict=True), strict=True)}
    )
    if mode == "zip":
        return swept
    return point_grid(swept, dims, dict(zip(dims, values, strict=True)), f"analysis {name!r}")


def is_persisted(analysis) -> bool:
    """Whether the analysis keeps its container under the study (``persist``, true unless declared false)."""
    return bool(_slot(analysis, "persist", True))


def run_analysis(
    analysis, results_root=None, *, write_root=None, compress: bool = True, datasets=None, source_dir=None
) -> Path:
    """Execute one declared analysis and persist its result. Returns the container path.

    Its ``used:`` arguments are read from *results_root* and its container is written to *write_root*, which defaults to *results_root*: a workflow rule reads what the rules before it wrote and writes where its own output is expected. A swept analysis (:func:`swept_axes`) evaluates every cell and writes one container laid out by value (:func:`_sweep`). *datasets* are the study's (``SimulationStudy.datasets``), needed by an analysis that reads a ``cohort``; *source_dir* is the study root a relative ``bids_root`` resolves against.

    An analysis declared ``persist: false`` is written to this process's transient root for its study instead (:func:`tvbo.data.dataref.transient_root`, deleted at exit) and registered under that study, so the analyses and experiments that read it in the same run resolve it, a figure, report or kit is refused it, and nothing of it is left under the study. A persisted write drops any such registration, so what reads the analysis next reads the container under the study.
    """
    import yaml

    from tvbo.data.experiment_result_io import write_container

    name = analysis_name(analysis)
    cohorts = used_cohorts(analysis, datasets, source_dir)
    axes = swept_axes(analysis)
    kwargs = _kwargs_of(analysis, results_root, datasets, source_dir)
    kwargs, node_coords = _on_one_node_order(analysis, kwargs)
    ds = _sweep(analysis, axes, kwargs, node_coords) if axes else _evaluate(analysis, kwargs, node_coords)

    persisted = is_persisted(analysis)
    out = results_root if write_root is None else write_root
    path = container_path(name, out if persisted else _dref.transient_root(results_root))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_container(ds, path, compress)
    _dref.register_transient(results_root, name, None if persisted else path)
    record = _provenance(analysis, (str(v)[len("observation__") :] for v in ds.data_vars), cohorts)
    # The declaration's own digest travels in the sidecar, so staleness is per analysis rather than "the spec file was touched" (see study_manifest._stale_or_missing_analyses) and the container has one companion rather than three.
    from tvbo.data.study_manifest import _analysis_fingerprint

    record["declaration_digest"] = _analysis_fingerprint(analysis, cohorts, network_digests(analysis, source_dir))
    _dref.sidecar_path(path).write_text(yaml.safe_dump(record, sort_keys=False))
    return path


def run_analyses(
    analyses,
    results_root=None,
    *,
    write_root=None,
    compress: bool = True,
    on_start=None,
    on_done=None,
    datasets=None,
    source_dir=None,
) -> list[Path]:
    """Execute ``analyses`` in the given order, returning the containers written.

    *write_root*, *datasets* and *source_dir* are handed to each :func:`run_analysis`.

    ``on_start(name)`` / ``on_done(name, path)`` report progress to a caller's logger without this module choosing an output style.

    Names are checked against each other first: a BIDS entity value keeps only the alphanumeric characters, so ``calcium_c10`` and ``calciumC10`` would write the same container and the second would silently replace the first.
    """
    listed = as_list(analyses)
    _reject_colliding_names([analysis_name(a) for a in listed])
    written: list[Path] = []
    for analysis in listed:
        name = analysis_name(analysis)
        if on_start:
            on_start(name)
        path = run_analysis(
            analysis, results_root, write_root=write_root, compress=compress, datasets=datasets, source_dir=source_dir
        )
        written.append(path)
        if on_done:
            on_done(name, path)
    return written


def _reject_colliding_names(names) -> None:
    """Raise when two analysis names reach the same container filename."""
    from collections import defaultdict

    from tvbo.adapters.bids import entity_value

    by_value = defaultdict(list)
    for name in names:
        by_value[entity_value(name)].append(str(name))
    clashes = {value: found for value, found in by_value.items() if len(set(found)) > 1}
    if clashes:
        detail = "; ".join(
            f"{', '.join(sorted(set(found)))} -> ana-{value}_result.h5" for value, found in sorted(clashes.items())
        )
        raise ValueError(
            f"analyses whose names reach the same container: {detail}. A BIDS entity value keeps only the "
            f"alphanumeric characters, so rename one of them."
        )


def study_analyses(study) -> list:
    """A study's declared analyses as a list, whatever spelling the loader produced."""
    return as_list(_slot(study, "analyses"))
