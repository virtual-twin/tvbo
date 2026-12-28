# Copyright © 2023 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""Utilities Module for TVB-O.

Core utilities: ``Bunch`` container, PyTree formatting, YAML I/O, and metadata traversal helpers.

Plotting utilities (colors, colormaps, ``multiview``) have moved to ``tvbo.plot.utils`` and are re-exported here for backward compatibility.

Analysis functions (``per_window_fc``, ``ttest_correlation_strength``) have moved to ``tvbo.analysis``.
"""

import json
import numbers
from contextlib import contextmanager
from os.path import abspath, dirname, join
from pathlib import Path
from uuid import uuid4

import numpy as np

from tvbo.utils.pytree import Pytree

cm = 1 / 2.54
ROOT_DIR = abspath(dirname(__file__))


@contextmanager
def written_whole(target: Path):
    """Yield the path of a partial file beside *target*, which takes *target*'s place once the block has written it and is removed when the block fails.

    A reader of *target* so never meets a part of it. The partial name is random because the writers of one file, such as the shards of a cluster job on a shared store or runs in separate containers, can have the same process id.
    """
    part = target.with_name(f".{target.name}.{uuid4().hex}.part")
    try:
        yield part
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def domain_enforcement(domain) -> str:
    """Normalise a state-variable domain's enforcement mode to a plain string.

    Returns one of ``'none'`` (default — descriptive metadata only), ``'clamp'`` (hard-clip to [lo, hi]) or ``'wrap'`` (periodic). Accepts a Range/domain object (reads its ``enforce`` slot), a bare ``DomainEnforcement`` value, or ``None``. Normalises across both generated representations of the enum — the pydantic ``(str, Enum)`` (compare via ``.value``) and the gen-python permissible value (compare via ``str()``) — so callers can simply test ``domain_enforcement(sv.domain) == 'clamp'``.
    """
    enf = getattr(domain, "enforce", domain)
    if enf is None:
        return "none"
    val = getattr(enf, "value", None)
    if isinstance(val, str):
        return val
    return str(enf).rsplit(".", 1)[-1]


def range_point_count(domain) -> int:
    """How many points a swept `Range` spans: its declared `n`, else the points `step` lays from `lo` to `hi` inclusive, else 50.

    The one count every reader of an exploration axis uses, so the generated grid and the run options that count its cells (`--limit`, `--shard`, a workflow kit's fan-out) never disagree on a domain that declares neither `n` nor `step`.
    """
    if getattr(domain, "n", None):
        return int(domain.n)
    step, lo, hi = getattr(domain, "step", None), getattr(domain, "lo", None), getattr(domain, "hi", None)
    if step and lo is not None and hi is not None:
        return int(round((float(hi) - float(lo)) / float(step))) + 1
    return 50


def initial_value(sv, default=0.1) -> float:
    """The initial value a state variable declares, else *default*.

    ``StateVariable.initial_value`` has no schema default: undeclared is ``None`` and means "the spec did not say", which is what makes the fallback the caller's to name.
    A model state starts at the generic 0.1; an observation reduction's accumulator starts at its reduction identity ``0.0``, which is a different question and so is passed explicitly.

    The slot used to carry ``ifabsent: float(0.1)``, which materialised 0.1 for every state variable. That made "undeclared" unrepresentable — every consumer's own ``is None`` fallback was unreachable, and a reduction observer could not distinguish a declared 0.1 from a spec that said nothing.
    """
    v = getattr(sv, "initial_value", None)
    return float(v) if v is not None else float(default)


def parameter_number(value):
    """A parameter's declared value as plain numbers, uniform sequences collapsed.

    ``Parameter.value`` is scalar for most models, one entry per mode for a multi-mode one, and a matrix for a mode-coupled one (``ReducedSetHindmarshRose``'s ``A_ik``), so it nests to arbitrary depth. A sequence whose entries are all equal collapses to the scalar it means; anything else keeps its shape, because reducing a genuinely heterogeneous value to its first entry would silently change the model.

    Backends that can only emit scalars use this to decide, rather than each deciding differently — or, as the PyRates emitter did, calling ``float()`` and raising.
    """
    if isinstance(value, (list, tuple)):
        items = [parameter_number(v) for v in value]
        return items[0] if items and all(i == items[0] for i in items) else items
    return float(value)


def register_recipe_code_paths(source_file, code_source=None) -> list:
    """Make a recipe's callable code importable — the ``code/`` convention, or a declared :class:`CodeSource` (a local directory or a git repository).

    A recipe references custom builders and analysis callables by bare module name (e.g. ``module: taher2019_analysis``); their directory must be on ``sys.path`` for ``import`` to resolve them. Resolution:

    1. **Explicit ``code_source``** (a ``CodeSource`` or dict on the study) — decouples the specification from where its code lives:
         * ``path`` — a directory (relative to the recipe YAML, or absolute); or
         * ``git`` — a repository shallow-cloned and cached under
           ``~/.cache/tvbo/code_sources/<url+ref hash>``, checked out at ``ref``.
       An optional ``subdir`` narrows which directory of the source is used.
    2. **Convention** (no ``code_source``) — the ``code/`` subdir beside the recipe YAML.

    Registering at load time, once and left in place (callables resolve lazily during a run), lets ``tvbo run`` / ``tvbo workflow`` and notebooks load a recipe without a ``PYTHONPATH`` prefix. The dir goes to the front of ``sys.path`` (matching ``PYTHONPATH``) and is skipped when already present.
    Returns the paths newly inserted.
    """
    import sys
    from pathlib import Path

    entries = []
    if code_source is not None:
        resolved = _resolve_code_source(code_source, source_file)
        if resolved:
            entries = [str(resolved)]
    if not entries and source_file:  # no (or empty) code_source -> code/ convention
        code_dir = Path(source_file).resolve().parent / "code"
        if code_dir.is_dir():
            entries = [str(code_dir)]

    inserted = []
    for entry in entries:
        if entry not in sys.path:
            sys.path.insert(0, entry)
            inserted.append(entry)
    return inserted


def _resolve_code_source(code_source, source_file):
    """Resolve a ``CodeSource`` (local ``path`` or ``git`` repo) to a directory on disk, applying an optional ``subdir``. ``path``/``git`` are mutually exclusive."""
    from pathlib import Path

    get = code_source.get if isinstance(code_source, dict) else (lambda k: getattr(code_source, k, None))
    path, git, ref, subdir = get("path"), get("git"), get("ref"), get("subdir")
    if path and git:
        raise ValueError("CodeSource: 'path' and 'git' are mutually exclusive")
    if git:
        base = _fetch_git_code_source(git, ref)
    elif path:
        base = Path(path)
        if not base.is_absolute():
            if not source_file:
                raise ValueError(f"CodeSource: relative path {path!r} needs a recipe file to anchor to")
            base = Path(source_file).resolve().parent / base
    else:
        return None
    resolved = (Path(base) / subdir if subdir else Path(base)).resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"CodeSource resolved to a non-directory: {resolved}")
    return resolved


def _fetch_git_code_source(url, ref=None):
    """Shallow-clone (and cache) a git code source; return the local clone dir.

    Cached by ``sha1(url@ref)`` under ``$TVBO_CACHE`` (default ``~/.cache/tvbo``) so a re-run reuses the clone. A branch/tag uses ``--branch``; a bare commit (which ``--branch`` rejects) falls back to a full clone + ``checkout``. The cache is never refreshed, so a **mutable ref (branch) is pinned to its first-clone state** — pin a tag or commit for reproducibility, or delete the cache dir to re-fetch.
    """
    import hashlib
    import os
    import shutil
    import subprocess
    from pathlib import Path

    key = hashlib.sha1(f"{url}@{ref or 'HEAD'}".encode(), usedforsecurity=False).hexdigest()[:16]
    cache = Path(os.environ.get("TVBO_CACHE", Path.home() / ".cache" / "tvbo")) / "code_sources" / key
    if (cache / ".git").is_dir():
        return cache
    shutil.rmtree(cache, ignore_errors=True)  # clear any partial/corrupt leftover
    cache.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1"] + (["--branch", ref] if ref else []) + [url, str(cache)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return cache
    except FileNotFoundError as e:
        raise RuntimeError(f"CodeSource git fetch needs `git` on PATH ({url})") from e
    except subprocess.CalledProcessError as e:
        shutil.rmtree(cache, ignore_errors=True)
        if not ref:
            raise RuntimeError(f"CodeSource git fetch failed ({url}): {e.stderr}") from e
        try:  # ref may be a bare commit — clone then checkout
            subprocess.run(["git", "clone", url, str(cache)], check=True, capture_output=True, text=True)
            subprocess.run(["git", "-C", str(cache), "checkout", ref], check=True, capture_output=True, text=True)
            return cache
        except subprocess.CalledProcessError as e2:
            shutil.rmtree(cache, ignore_errors=True)
            raise RuntimeError(f"CodeSource git fetch failed ({url}@{ref}): {e2.stderr}") from e2


def bind_function_arguments(func_name, formal, actual) -> dict:
    """Pair a model function's declared arguments with one call site's actual arguments.

    A mismatch names the function and both arities. `arguments:` is an optional slot, so a schema-legal recipe can declare a function whose declaration and calls disagree; the two failure modes either side of this are both unhelpful. Silently truncating (a bare `zip`) inlines a body with a formal symbol left unbound, which surfaces much later as a wrong equation. Raising `zip()`'s own message names neither the function nor the recipe, and in the NeuroML path it fires inside a sympy replace callback, so the traceback is all sympy internals.

    Returns `{formal: actual}`, keyed by whatever the caller passed as *formal* — names or `Symbol`s alike.
    """
    formal, actual = list(formal), list(actual)
    if len(formal) != len(actual):
        declared = ", ".join(str(f) for f in formal) or "none"
        raise ValueError(
            f"model function {func_name!r} declares {len(formal)} argument(s) ({declared}) "
            f"but is called with {len(actual)}. The `arguments:` list and the call in the "
            "equation have to agree."
        )
    return dict(zip(formal, actual, strict=True))


def as_list(obj) -> list:
    """Normalize a keyed-dict-or-list collection to a list of its members.

    TVBO keyed collections (``parameters``, ``space``, …) are dicts keyed by each member's identifier, but may also appear as plain lists. Returns the member values in either case (``None`` -> ``[]``).

    A scalar becomes a one-element list. Strings especially: they are iterable, so ``list("/data")`` would silently yield one entry *per character* — which is how a single ``--set container_binds=/data/cephfs-1`` turned into a bind of ``/,d,a,t,a,…``. No caller ever wants a string split into characters. A record is one member, not its field list, though a Pydantic model iterates its fields.
    """
    from pydantic import BaseModel

    if obj is None:
        return []
    if isinstance(obj, (str, bytes, BaseModel)):
        return [obj]
    if hasattr(obj, "values"):
        return list(obj.values())
    try:
        return list(obj)
    except TypeError:  # a genuine scalar (int, float, …)
        return [obj]


def environment_requirements(node) -> list:
    """The packages *node*'s own ``environment`` lists, none where it has no environment."""
    return as_list(getattr(getattr(node, "environment", None), "requirements", None))


def mappings(node, path: tuple = ()):
    """Every `(path, mapping)` of nested data, a list entry under its index."""
    if isinstance(node, dict):
        yield path, node
        children = node.items()
    elif isinstance(node, list):
        children = enumerate(node)
    else:
        return
    for key, value in children:
        yield from mappings(value, (*path, key))


def keyed_items(collection, kind: str = "collection") -> list:
    """A keyed collection's ``(key, member)`` pairs, whichever spelling holds it.

    A keyed collection is a mapping; the schema also allows the list spelling, whose members carry their own ``name``. Anything else raises: a reader that answers "nothing here" for a shape it did not recognise reports an empty collection as an empty *result*, which is how an unchecked ``from_datamodel`` load went unchecked.
    """
    if collection is None:
        return []
    if hasattr(collection, "items"):
        return list(collection.items())
    if isinstance(collection, (list, tuple)):
        return [(getattr(member, "name", None), member) for member in collection]
    raise TypeError(f"cannot read {kind} names from {type(collection).__name__}")


def normalize_params(params) -> dict:
    """Normalize a ``parameters`` collection to a flat ``{name: param}`` dict.

    Accepts the keyed mapping ``{weight: Parameter(...)}``, the list-of-mappings ``[{weight: {value: 1.0}}, ...]`` that raw YAML may produce, and a list of ``Parameter`` objects. Applies to edge, node and dynamics parameter collections alike.
    """
    if not params:
        return {}
    if isinstance(params, (list, tuple)):
        out = {}
        for item in params:
            if isinstance(item, dict):
                out.update({str(k): v for k, v in item.items()})
            elif getattr(item, "name", None) is not None:
                out[str(item.name)] = item
        return out
    try:
        return {str(k): v for k, v in params.items()}
    except AttributeError:
        return {}


def parameters_acted_on(experiment, dynamics) -> dict[str, str]:
    """What in *experiment* acts on each parameter of *dynamics*, as ``{name: "fitted by …; tuned by …; continued by …; held by …; swept by …"}`` in the dynamics' order.

    The optimizations whose stages fit a parameter, the algorithms whose update rules tune it, the continuations that vary it (`free_parameters`) or hold it (`held_parameters`) and the explorations whose ``space`` sweeps it are named by their keys, each kind only when one acts. A reference reaches *dynamics* when it is bare or its owner is the dynamics' name or ``dynamics``.
    """
    references = []
    for key, optimization in keyed_items(getattr(experiment, "optimizations", None), "optimizations"):
        for stage in [optimization, *as_list(getattr(optimization, "stages", None))]:
            references += [
                ("fitted", key, getattr(entry, "parameter", None) or entry)
                for entry in as_list(getattr(stage, "free_parameters", None))
            ]
    for key, algorithm in keyed_items(getattr(experiment, "algorithms", None), "algorithms"):
        references += [("tuned", key, rule.target_parameter) for rule in as_list(getattr(algorithm, "update_rules", None))]
    for key, continuation in keyed_items(getattr(experiment, "continuations", None), "continuations"):
        references += [
            ("continued", key, parameter)
            for _, parameter in keyed_items(getattr(continuation, "free_parameters", None), "free_parameters")
        ]
        references += [("held", key, held.parameter) for held in as_list(getattr(continuation, "held_parameters", None))]
    for key, exploration in keyed_items(getattr(experiment, "explorations", None), "explorations"):
        references += [
            ("swept", key, getattr(axis, "parameter", None) or axis_key)
            for axis_key, axis in keyed_items(getattr(exploration, "space", None), "space")
        ]
    parameters = normalize_params(getattr(dynamics, "parameters", None))
    owners = {"", "dynamics", str(getattr(dynamics, "name", None))}
    acts = {name: {"fitted": [], "tuned": [], "continued": [], "held": [], "swept": []} for name in parameters}
    for kind, key, reference in references:
        owner, _, name = str(reference if isinstance(reference, str) else getattr(reference, "name", "")).rpartition(".")
        if name in acts and owner.rpartition(".")[2] in owners and str(key) not in acts[name][kind]:
            acts[name][kind].append(str(key))
    return {
        name: "; ".join(f"{kind} by {', '.join(keys)}" for kind, keys in kinds.items() if keys)
        for name, kinds in acts.items()
        if any(kinds.values())
    }


def delay_declaration(network) -> str | None:
    """How *network* declares its delays (`Network.delay_declaration`); ``None`` where it declares none or cannot be asked."""
    declaration = getattr(network, "delay_declaration", None)
    return declaration() if callable(declaration) else None


def network_couplings(network) -> dict:
    """*network*'s couplings, keyed by the role each fills.

    A coupling acts over a connectivity, so this slot is the only place one is declared and every backend reads it through here, in either spelling of the collection. A `GraphRunner` holds its one coupling itself.
    """
    held = getattr(network, "coupling", None)
    if hasattr(held, "post_expression"):
        held = [held]
    return {str(key): coupling for key, coupling in keyed_items(held, "coupling")}


def connections_delayed(network) -> bool:
    """Whether *network*'s connections carry their delays: under a delayed coupling, or where it declares no coupling."""
    couplings = network_couplings(network).values()
    return not couplings or any(coupling.delayed for coupling in couplings)


def coupling_parameters_path(network, coupling) -> str:
    """Where generated code reads *coupling*'s parameters in the experiment's parameter collection: ``coupling`` when *network* declares one coupling, ``coupling.<role>`` when it declares several, as `tvbo.behaviour.experiment._hoist_coupling_parameters` keys them."""
    couplings = network_couplings(network)
    if len(couplings) <= 1:
        return "coupling"
    role = next((key for key, value in couplings.items() if value is coupling), str(coupling.name))
    return f"coupling.{role}"


def edge_param(edge, name: str, default=None):
    """A named quantity off an ``Edge``: its ``parameters`` entry, else its own slot.

    ``weight``/``delay``/``distance`` are both first-class ``Edge`` slots and valid entries in the generic ``parameters`` collection, so a recipe may spell either. ``parameters`` wins when both are set. This is the single reader every backend goes through, so one recipe cannot mean different connectomes on different backends. Returns the value verbatim (no coercion), or *default*.
    """
    p = normalize_params(getattr(edge, "parameters", None)).get(name)
    if p is not None:
        val = getattr(p, "value", p)
        if val is not None:
            return val
    scalar = getattr(edge, name, None)
    if isinstance(scalar, bool) or scalar is None:
        return default
    return scalar if isinstance(scalar, (int, float)) else default


NOISE_SCOPE = "noise."
"""The prefix of an exploration axis that stands for every noise declaration of the experiment at once."""

_NETWORK_EDGE_ALIASES = {
    "weight": "weight",
    "length": "length",
    "lengths": "length",
}
"""Shortcuts for the canonical ``network.edges.<label>``, each resolving to a connectome matrix through ``Network.matrix()``: ``weight``, the weights' only name (register WT1), and ``length`` with its plural."""


def edge_index(target, edges) -> int | None:
    """The position in *edges* that an event's ``target_component`` *target* names, counted from 0, else ``None``.

    A target names an edge by its ``label`` or as ``edge_<n>``, the n-th listed edge counted from 1 in declaration order. The position is not checked against the list, so a caller tells a numbered edge that is not listed from a target that names no edge.
    """
    import re

    labels = {str(edge.label): k for k, edge in enumerate(edges) if getattr(edge, "label", None)}
    numbered = re.fullmatch(r"edge_(\d+)", str(target))
    return labels.get(str(target), int(numbered.group(1)) - 1 if numbered else None)


def labels_offered(unknown, carried, *, up_to: int = 20) -> str:
    """What a refusal of the labels *unknown* offers from the labels *carried*: all of them when there are at most *up_to*, else the nearest to each unknown one by spelling."""
    import difflib

    carried = [str(label) for label in carried]
    if len(carried) <= up_to:
        return ", ".join(carried)
    near = sorted({match for label in unknown for match in difflib.get_close_matches(str(label), carried, n=3)})
    return f"the nearest are {', '.join(near) or 'none'}"


def edge_label(ref):
    """Canonical ``Network.matrix()`` label for a network reference, else ``None``.

    The one resolver for every way a recipe can point at a connectome matrix, so a transform equation, an observation source and an exploration axis cannot mean different matrices by the same name. Accepts the fully-qualified form (``network.weight``, ``network.edges.length``), the explicit ``edges.<label>`` form (any label), and the bare ``weight``, ``length`` and ``lengths`` shortcuts. Returns ``None`` for anything that is not a connectome-matrix reference (state variables, ``network.observations.*``, ...), which callers route through their normal path.
    """
    if not isinstance(ref, str):
        return None
    r = ref[len("network.") :] if ref.startswith("network.") else ref
    if r.startswith("edges."):
        return r.split("edges.", 1)[1] or None
    return _NETWORK_EDGE_ALIASES.get(r)


def transform_target(func):
    """The edge attribute a ``transforms:`` entry rewrites, or ``None``: its ``output``, else its ``name``.

    ``name`` identifies the entry, so two transforms of one attribute cannot both be named after it: the first is (``name: weight``), and each later one names the attribute as its ``output`` (``name: cohortScale``, ``output: weight``). They apply in the order declared. Reading the target through here says which of the two meanings a call site wants.
    """
    return getattr(func, "output", None) or getattr(func, "name", None)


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

The canonical key is the entry in ``tvbo/database/integrators/`` and the label of the ontology class carrying the method's symbolic form; the tuple holds the spellings a recipe may write instead. The key itself and its lowercase form are always accepted, so only genuinely different spellings are listed — ``rk4`` for ``RungeKutta4thOrder``, the ``Deterministic``/``Stochastic`` suffixes a TVB import writes (in tvbo a method is stochastic because noise is declared, not because it is spelled so).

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


def sanitize_name(name) -> str:
    """Sanitise a name into a filesystem- and rule-safe token (keep alnum, ``_``, ``-``)."""
    import re

    return re.sub(r"[^0-9A-Za-z_-]+", "_", str(name))


def is_array_valued(value) -> bool:
    """Return True if a parameter value is an array constant rather than a scalar.

    Array-valued parameters (e.g. mode-coupling matrices, Gaussian-quadrature vectors) are stored as nested lists/tuples in YAML or as ``np.ndarray`` when set programmatically. Scalar-only call sites (``float(p.value)`` substitution, sympy ``subs``) must skip them. Single source of truth so list/tuple *and* ndarray are treated consistently everywhere.
    """
    return isinstance(value, (list, tuple, np.ndarray))


def is_int(value) -> bool:
    """Whether *value* is an int, a ``bool`` not counting as one."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def coerce_value(raw: str):
    """A command-line value as the type it spells: a JSON list or object, a bool, an int, a float, else the string unchanged."""
    text = raw.strip()
    if text[:1] in ("[", "{"):
        try:
            return json.loads(text)
        except ValueError:
            return raw
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return raw


def deep_merge(base: dict, override: dict, *, drop_null: bool = False) -> dict:
    """Recursively merge ``override`` onto ``base``, returning a new dict.

    Nested dicts are merged key-by-key, so an override can replace a single leaf while inheriting its siblings from ``base`` — e.g. ``{parameters: {a: {value: 1}}}`` overrides only ``a.value`` and keeps every other parameter from ``base``. Any key whose two sides are not both dicts is taken from ``override``. Neither input is mutated.

    This is the field-level precedence used when a spec sourced by ``iri`` is refined by inline metadata: the inline value supervenes and the source (registry entry / ontology default) fills the gaps.

    With ``drop_null`` an override value of ``None`` removes the key at that level instead of setting it, which is how a variant declared as the difference from a curated record drops a slot it does not want (``optimizations: null``).
    """
    out = dict(base)
    if not override:
        return out
    for k, v in override.items():
        if v is None and drop_null:
            out.pop(k, None)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v, drop_null=drop_null)
        else:
            out[k] = v
    return out


# Backward-compatible re-exports (moved to tvbo.plot.utils)
def __getattr__(name):
    _plot_names = {
        "get_logo",
        "hex2rgba",
        "get_cmap",
        "get_continuous_cmap",
        "multiview",
        "tvb_colors",
    }
    if name in _plot_names:
        from tvbo.plot import utils as _plot_utils

        if name == "tvb_colors":
            return _plot_utils.tvb_colors_simple
        return getattr(_plot_utils, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class Bunch(Pytree, dict):
    """Dictionary with attribute access and optional JAX PyTree support.

    Extends dict to allow both ``bunch["key"]`` and ``bunch.key`` access.
    Registered as a JAX pytree whose children are its values, keyed by name, so traversal order is the sorted keys.

    Based on scikit-learn's ``sklearn.utils.Bunch``.

    See Also:
        https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html
    """

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{key}'") from None

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError:
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{key}'") from None

    def __dir__(self):
        return list(super().__dir__()) + list(self.keys())

    def __repr__(self):
        items = ", ".join(f"{k}={v!r}" for k, v in self.items())
        return f"{type(self).__name__}({items})"

    def copy(self):
        """Return a shallow copy as a new `Bunch`.

        Returns:
            A `Bunch` containing the same key/value pairs as this instance.
        """
        return Bunch(self)

    def _pytree_leaves(self) -> dict:
        return dict(self)

    def _pytree_static(self) -> str:
        return ""

    @classmethod
    def _pytree_build(cls, static, leaves):
        return cls(leaves)


def numbered_print(text):
    """Print `text` with each line prefixed by a zero-padded line number.

    Line numbers start at 1 and are padded to the width of the largest number so the printed numbers stay aligned.

    Args:
        text: The multi-line string to print.
    """
    lines = text.splitlines()
    max_line_num = len(str(len(lines)))
    for i, line in enumerate(lines, start=1):
        print(f"{i:0{max_line_num}} {line}")


def format_pytree_as_string(
    pytree,
    name: str = "root",
    prefix: str = "",
    is_last: bool = False,
    show_numerical_only: bool = False,
    is_root: bool = True,
    hide_none: bool = False,
    show_array_values: bool = False,
) -> str:
    """Recursively formats a JAX pytree structure as a string with Unicode box-drawing characters.

    An object is shown by its attributes, leaving out the slots a record states as null (:data:`tvbo.datamodel.dialect.NULLS_ATTRIBUTE`), which are bookkeeping, not state.

    Args:
        pytree (Any): The pytree to format.
        name (str): The name of the current node.
        prefix (str): Current line prefix.
        is_last (bool): Whether the current node is the last child of its parent.
        show_numerical_only (bool): If True, only show arrays and numerical types (float, int, etc.).
        is_root (bool): Whether this node is the root of the tree.
        hide_none (bool): If True, fields with None values will be hidden.
        show_array_values (bool): If True, print full array values instead of summaries.

    Returns:
        str: The formatted string representation of the pytree.
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    # Unicode box-drawing characters for the tree structure
    space = "    "
    branch = "│   "
    tee = "├── "
    last = "└── "

    # Initialize the result string
    result = []

    # Special handling for root element
    if is_root:
        current_prefix = ""  # Root has no prefix
        next_prefix = ""  # Children of root start without vertical bars
    else:
        # Determine the current line prefix
        current_prefix = prefix + (last if is_last else tee)
        # Determine the prefix for children
        next_prefix = prefix + (space if is_last else branch)

    # Check if the object is a string
    if isinstance(pytree, str):
        if not show_numerical_only:
            result.append(f'{current_prefix}{name}: "{pytree}"')
        return "\n".join(result)

    # Check if the object is None
    if pytree is None:
        if not hide_none and not show_numerical_only:
            result.append(f"{current_prefix}{name}: NoneType")
        return "\n".join(result)

    # Check if the object is a JAX array
    if isinstance(pytree, (jnp.ndarray, np.ndarray)):
        if show_array_values:
            result.append(f"{current_prefix}{name}: {pytree}")
        else:
            result.append(f"{current_prefix}{name}: {eqx.tree_pformat(pytree)}")
        return "\n".join(result)

    # Try to flatten the pytree
    try:
        leaves, _ = jax.tree_util.tree_flatten(pytree)
        # If it's a leaf (i.e., it has no children), format its type
        if not leaves or (len(leaves) == 1 and pytree is leaves[0]):
            # For numerical types, always display the value
            if isinstance(pytree, (int, float, bool, complex)):
                result.append(f"{current_prefix}{name}: {pytree}")
            # For other types, check filter setting
            elif not show_numerical_only:
                result.append(f"{current_prefix}{name}: {type(pytree).__name__}")
            return "\n".join(result)

        # Otherwise, format it as a container and process its children
        result.append(f"{current_prefix}{name}")

        # If it's a dictionary, iterate through its key-value pairs
        if isinstance(pytree, dict):
            items = list(pytree.items())
            for i, (key, value) in enumerate(items):
                child_result = format_pytree_as_string(
                    value,
                    str(key),
                    next_prefix,
                    i == len(items) - 1,
                    show_numerical_only,
                    False,
                    hide_none,
                    show_array_values,
                )
                if child_result:  # Only append if there's content (might be empty with show_numerical_only)
                    result.append(child_result)

        # If it's a dataclass or a custom class with __dict__ attribute
        elif hasattr(pytree, "__dict__"):
            from tvbo.datamodel.dialect import NULLS_ATTRIBUTE

            items = [(key, value) for key, value in pytree.__dict__.items() if key != NULLS_ATTRIBUTE]
            for i, (key, value) in enumerate(items):
                child_result = format_pytree_as_string(
                    value,
                    key,
                    next_prefix,
                    i == len(items) - 1,
                    show_numerical_only,
                    False,
                    hide_none,
                    show_array_values,
                )
                if child_result:
                    result.append(child_result)

        # If it's a sequence (like list or tuple)
        elif hasattr(pytree, "__len__") and not isinstance(pytree, (str, bytes, bytearray)):
            for i, item in enumerate(pytree):
                child_result = format_pytree_as_string(
                    item,
                    f"[{i}]",
                    next_prefix,
                    i == len(pytree) - 1,
                    show_numerical_only,
                    False,
                    hide_none,
                    show_array_values,
                )
                if child_result:
                    result.append(child_result)

        # For other types of containers
        else:
            result.append(f"{current_prefix}{name}: {type(pytree).__name__} (unknown structure)")

    except Exception:
        # Not flattenable as a pytree, so it is a leaf.
        if isinstance(pytree, str):
            if not show_numerical_only:
                result.append(f'{current_prefix}{name}: "{pytree}"')
        # For numerical types, always display the value
        elif isinstance(pytree, (int, float, bool, complex)):
            result.append(f"{current_prefix}{name}: {pytree}")
        # For other types, check filter setting
        elif not show_numerical_only:
            result.append(f"{current_prefix}{name}: {type(pytree).__name__}")

    return "\n".join(result)


def pretty_print_pytree(
    pytree,
    name: str = "root",
    prefix: str = "",
    show_numerical_only: bool = False,
    hide_none: bool = False,
) -> None:
    """Prints a pretty formatted representation of a JAX pytree structure.

    Args:
        pytree (Any): The pytree to print.
        name (str): The name of the current node.
        prefix (str): Current line prefix.
        show_numerical_only (bool): If True, only show arrays and numerical types (float, int, etc.).
        hide_none (bool): If True, fields with None values will be hidden.

    Returns:
        None
    """
    formatted_string = format_pytree_as_string(pytree, name, prefix, False, show_numerical_only, True, hide_none)
    print(formatted_string)


# ---- YAML utilities ----
def is_unset(value) -> bool:
    """Whether *value* carries no declaration: ``None``, or an empty list, tuple or mapping, which LinkML leaves a multivalued slot nobody filled in; checked by type, since an array cannot be compared with ``[]``."""
    return value is None or (isinstance(value, (list, tuple, dict)) and not value)


INHERITING_SLOTS = {("Optimization", "integration")}
"""The ``(class, slot)`` pairs whose record takes what it does not state from another record, a fit's integration from its experiment's, so that only the slots it states are written."""


def record_dict(model, stated_only: bool = False) -> dict:
    """A generated Pydantic model as the mapping a record states it by.

    The identifier first, then the schema's own slot order, which is the order the generated class declares its fields in. A slot holding ``None`` or an empty collection is omitted: a record states what it says, and a slot nobody wrote is not part of it. A slot the record states as null, which its recipe wrote as null over the value the curated record its ``iri`` names gives it or an override set to none over a value, is written as ``null`` while it holds none (:func:`tvbo.datamodel.dialect.stated_nulls`), so the record read back under that ``iri`` does not take the value again. With *stated_only*, a default nobody wrote is omitted too, as it is for the records of `INHERITING_SLOTS`. Nested models recurse, a date becomes its ISO form, and every other value is passed through — an ``inf`` bound stays ``inf`` rather than becoming the ``null`` a JSON round-trip makes of it.

    The one place the Pydantic form of a record is turned into data, so `to_yaml` and any other consumer cannot disagree about what the record says.
    """
    import datetime
    from enum import Enum

    from pydantic import BaseModel

    from tvbo.datamodel.dialect import identifier_field, stated_nulls

    def value_of(value):
        if isinstance(value, BaseModel):
            return record_dict(value)
        if isinstance(value, dict):
            return {k: value_of(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [value_of(v) for v in value]
        if isinstance(value, (datetime.date, datetime.datetime)):
            return value.isoformat()
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, (np.generic, np.ndarray)):
            return value.tolist()
        return value

    fields = type(model).model_fields
    identifier = identifier_field(type(model))
    names = ([identifier] if identifier in fields else []) + [n for n in fields if n != identifier]
    nulls = stated_nulls(model)
    classes = {cls.__name__ for cls in type(model).__mro__}
    record = {}
    for name in names:
        if stated_only and name not in model.model_fields_set:
            continue
        held = getattr(model, name, None)
        inherits = isinstance(held, BaseModel) and any((cls, name) in INHERITING_SLOTS for cls in classes)
        stated = record_dict(held, stated_only=True) if inherits else value_of(held)
        if (stated is None and name not in nulls) or (isinstance(stated, (list, dict)) and not stated):
            continue
        record[fields[name].alias or name] = stated
    return record


def to_dict(obj) -> dict:
    """A datamodel object as the mapping its record states: the data `to_yaml` writes, before it is text.

    One entry point, so a caller that needs the record as data — to add a file envelope, to write a companion beside it — does not serialise to YAML and parse it back.
    """
    return record_dict(obj)


def to_yaml(obj, filepath: str | None = None) -> str:
    """Dump a datamodel object to canonical TVBO YAML, the record `to_dict` states.

    Args:
        obj (object): Datamodel object to serialize.
        filepath (str | None): Optional path to write YAML.

    Returns:
        str: File path when written to disk, otherwise the YAML string.
    """
    import pathlib

    import yaml as _yaml

    produced = _yaml.safe_dump(to_dict(obj), sort_keys=False, allow_unicode=True)
    if filepath:
        pathlib.Path(filepath).write_text(produced, encoding="utf-8")
        return filepath
    return produced


def add_to_parameters_collection(key, value, path, parameters):
    """Adds a value to a Bunch object using the provided path, without inserting a redundant sub-level.

    A Parameter may carry both a scalar ``value`` AND a nested ``distribution`` (e.g.
    ``omega_mean_hz = 10 Hz + Normal(mean, std)``): its scalar and the distribution's sub-parameters navigate through the same name. The two must coexist rather than overwrite — a scalar already stored at a name is preserved under a reserved ``value`` key when that name has to become a sub-Bunch, and a scalar written onto a name that is already a sub-Bunch is stored under ``value`` instead of clobbering the sub-tree.
    """
    current_level = parameters
    for part in path:
        if part == "parameters":
            continue
        if part == key:
            continue  # the final leaf is written after the loop; never turn it into a Bunch
        part_key = str(part) if isinstance(part, int) else part
        existing = current_level.get(part_key)
        if not isinstance(existing, Bunch):
            nested = Bunch()
            if existing is not None:
                nested["value"] = existing  # keep a scalar leaf already stored at this name
            current_level[part_key] = nested
        current_level = current_level[part_key]
    final_key = str(key) if isinstance(key, int) else key
    existing = current_level.get(final_key)
    if isinstance(existing, Bunch):
        existing["value"] = value.value  # a nested sub-tree already occupies this slot
    else:
        current_level[final_key] = value.value


def traverse_metadata(
    metadata,
    target_instance=None,
    path=None,
    callback=None,
    callback_kwargs=None,
    keys_to_exclude=(),
):
    """Recursively traverses the attributes of a metadata object, calling a callback on each Parameter."""
    if target_instance is None:
        from tvbo import datamodel as tvbo_datamodel

        target_instance = tvbo_datamodel.Parameter
    if callback is None:
        callback = add_to_parameters_collection
    if callback_kwargs is None:
        callback_kwargs = {}
    if path is None:
        path = []

    def _is_datamodel_like(obj):
        try:
            mod = getattr(type(obj), "__module__", "")
            if mod.startswith("tvbo.datamodel."):
                return True
            for base in type(obj).mro():
                if getattr(base, "__module__", "").startswith("tvbo.datamodel."):
                    return True
        except Exception:
            pass
        return False

    if hasattr(metadata, "__dict__"):
        if isinstance(metadata, target_instance):
            if callback:
                callback(path[-1], metadata, path, **callback_kwargs)

        for attr_name, attr_value in metadata.__dict__.items():
            if attr_name in keys_to_exclude or attr_value is None:
                continue

            current_path = path + [attr_name]
            if _is_datamodel_like(attr_value):
                traverse_metadata(
                    attr_value,
                    target_instance,
                    current_path,
                    callback,
                    callback_kwargs,
                    keys_to_exclude,
                )
            elif isinstance(attr_value, list):
                for i, item in enumerate(attr_value):
                    traverse_metadata(
                        item,
                        target_instance,
                        current_path + [i],
                        callback,
                        callback_kwargs,
                        keys_to_exclude,
                    )
            elif isinstance(attr_value, dict):
                for key, value in attr_value.items():
                    traverse_metadata(
                        value,
                        target_instance,
                        current_path + [key],
                        callback,
                        callback_kwargs,
                        keys_to_exclude,
                    )
