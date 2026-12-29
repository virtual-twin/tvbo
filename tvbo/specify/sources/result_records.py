"""The records beside a container: the run, its sources, its dynamics and its network, and the array of it an output names."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from tvbo.specify.sources.labelled import HOLDS
from tvbo.specify.sources.references import reference_text
from tvbo.specify.sources.selection import plain_label


def sidecar_path(container) -> Path:
    """The one metadata sidecar beside a result container.

    YAML, and the only sidecar: a second JSON copy of a subset of the same fields is free to drift from it. ``tvbo export`` writes the JSON form from the pydantic representation when a publication step needs it.
    """
    return Path(container).with_suffix(".yaml")


def result_record(container) -> dict | None:
    """The recipe the run of a result container was frozen as, or ``None`` when it has none.

    It is the YAML beside the container (:func:`sidecar_path`), an empty one being a recipe that states nothing. A container named by ``sim-<id>`` in a dataset in the BEP034 layout has none beside it: its recipe is the description of that experiment in the dataset, with the values of its subject and of its session laid over it (:func:`tvbo.specify.sources.bids.read_description`), and it has none when the nearest dataset above it describes no such experiment.
    """
    from tvbo.explore.database import stem_entities
    from tvbo.specify.sources.study_layout import study_root
    from tvbo.specify.sources.yaml_loader import read_recorded

    container = Path(container)
    beside = sidecar_path(container)
    if beside.is_file():
        return read_recorded(beside) or {}
    entities = stem_entities(container.stem)
    if "sim" not in entities:
        return None
    from tvbo.specify.sources.bids import read_description

    try:
        return read_description(study_root(container), entities["sim"], entities.get("sub"), entities.get("ses"))
    except FileNotFoundError:
        return None


def network_companion_path(container) -> Path:
    """The frozen connectome of a result container's run: the file a run writes beside the container, named by the result's stem with ``_network`` in place of its last suffix (``exp-1_model-M_result.h5`` gives ``exp-1_model-M_network.yaml``), the rule `SimulationExperiment.get_network_stem` names it by. A ``sim-<id>`` container in a dataset in the BEP034 layout has none beside it, and its connectome is the network description its recipe names (:func:`result_record`)."""
    path = Path(container)
    beside = path.with_name(f"{path.stem.rsplit('_', 1)[0]}_network.yaml")
    if beside.is_file() or sidecar_path(path).is_file():
        return beside
    network = (result_record(path) or {}).get("network")
    described = network.get("data_file") if isinstance(network, dict) else None
    return Path(described) if described else beside


def source_producers(container) -> list[str]:
    """The algorithms a result container's run declared, last-declared first, read from its recipe (:func:`result_record`).

    A run with several algorithms records one copy of every observation per algorithm, and the last-declared one is where the run finished. A consumer that declares the same algorithms can name that order itself; one that declares none (a forward run warm-started from a fit) has only the source's own record to read it from. Empty when the container has no recipe, the recipe cannot be parsed, or it declares no algorithms.
    """
    import json

    import yaml

    try:
        spec = result_record(container) or {}
    except (yaml.YAMLError, json.JSONDecodeError):
        return []
    algs = spec.get("algorithms") if isinstance(spec, dict) else None
    names = list(algs.keys()) if isinstance(algs, dict) else [a.get("name") for a in algs or [] if isinstance(a, dict)]
    return [str(n) for n in reversed(names) if n]


@lru_cache(maxsize=64)
def run_dynamics(container: str) -> dict:
    """The ``dynamics`` entry of the recipe of *container* (:func:`result_record`), the model its run was integrated with; parsed once per container, so a caller that changes it works on a copy.

    Raises:
        ValueError: If the container has no recipe or the recipe records no dynamics, which is the case for an analysis result.
    """
    record = result_record(container)
    if record is None:
        raise ValueError(
            f"{Path(container).name} has no recipe, neither the provenance sidecar {sidecar_path(container).name} beside it nor the description of its experiment in a BEP034 dataset, so the model it was run with is unknown."
        )
    if not isinstance(record, dict) or not record.get("dynamics"):
        raise ValueError(
            f"The recipe of {Path(container).name} records no dynamics: only an experiment's result carries the model it was run with."
        )
    return record["dynamics"]


def match_output(keys: Iterable[str], output: str, prefer: Iterable[str] = ()) -> str:
    """Container data-var key for ``output`` — exact, or the ``<producer>__<name>`` suffix.

    A recorded state variable matches by name; a declared observation / estimate is stored ``observation__<name>`` / ``estimate__<name>``, so the trailing-``__`` suffix matches too. An EXACT match always wins: a container holding both a recorded ``power`` and an ``observation__power`` would otherwise resolve by dict iteration order, so one spec could bind different arrays in different containers. Shared by every consumer (figure layers, warm-start parameters, state seeds) so ``output`` addresses them all identically.

    An AMBIGUOUS bare name raises. A run with several algorithms records one copy of every observation per algorithm (``algorithm__fic__mean_H_e`` beside ``algorithm__fic_eib__mean_H_e``), so a bare name can have more than one suffix match, and returning the first by iteration order is the very failure the exact-match rule above exists to prevent — one spec binding different arrays in different containers. For a state seed it silently picks the wrong endpoint and nothing fails. *prefer* names producers in priority order and is how a caller RESOLVES such an ambiguity rather than merely refusing it: the first matching producer wins. A single candidate needs neither, so *prefer* is inert when the name is unambiguous.
    """
    keys = [str(k) for k in keys]
    for k in keys:
        if k == output:
            return k
    candidates = [k for k in keys if k.endswith(f"__{output}")]
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        for producer in prefer:
            hit = [k for k in candidates if f"__{producer}__" in k or k.startswith(f"{producer}__")]
            if hit:
                return hit[0]
        raise KeyError(
            f"cross-experiment sourcing: '{output}' is recorded by {len(candidates)} producers "
            f"({sorted(candidates)})"
            + (f" and none of them is one of {list(prefer)}" if prefer else "")
            + ". Qualify the output with its producer so the choice is declared, not guessed."
        )
    raise KeyError(
        f"cross-experiment sourcing: source container does not hold '{output}' "
        f"(looked for an exact match or a '*__{output}' observation/estimate; "
        f"have {sorted(keys)[:12]}{' …' if len(keys) > 12 else ''})."
    )


def network_trial(output, sel) -> tuple:
    """The trial a selection names for a ``network.`` output, as its value where it was read from a reference (:class:`Label`), and the selection without it: the trial goes to the per-trial check (:func:`output_array`), since the network a run froze holds one realisation and has no ``trial`` axis to select on. Any other output keeps its whole selection."""
    sel = dict(sel or {})
    trial = sel.pop("trial", None) if str(output).startswith("network.") else None
    return plain_label(trial), sel


def output_array(ds, container, output, trial=None):
    """The array ``output`` names in the result container at *container*, open as *ds*: the one reading of a reference's WHICH that :func:`resolve_dataref`, a figure layer and a custom panel's ``load_layer`` share.

    ``network.<name>`` and ``dynamics.<name>`` read what the run used from what it wrote beside its container, never by building it again: the network it froze (:func:`_run_network`) and a parameter value its recipe declares (:func:`_run_parameter`). Any other name is a data-variable of *ds*, found by :func:`match_output`. *trial* is the trial a reference's `sel` names for a ``network.`` output, which :func:`_run_network` checks against the trial the frozen network holds. A data-variable comes back under the axis names its producer declared (:func:`declared_axes`).
    """
    text = str(output)
    if text.startswith("network."):
        return _run_network(container, text.removeprefix("network."), trial)
    if text.startswith("dynamics."):
        return _run_parameter(container, ds, text.removeprefix("dynamics."))
    key = match_output(ds.data_vars, output)
    return declared_axes(ds[key], key)


def declared_axes(da, key: str):
    """*da*, read from the container variable *key*, with the axes and coordinates the writer prefixed ``<key>__`` back under their declared names.

    A saved ``ExperimentResult`` renames an axis to ``<variable>__<axis>`` whenever two of its variables carry same-named axes at different sizes, and the axis's coordinate with it. The prefix is a storage detail of the file, so the array a reader is handed says ``time`` where its observation declared ``time``, with the sample times on it. The padding mask a gather of whole-run cells keeps for such an axis, ``cell_holds__<variable>__<axis>`` (:data:`HOLDS`), is renamed with it, so :func:`trim_to_cell` finds the axis it masks. A name whose declared spelling the array already holds is left as stored.
    """
    prefix = f"{key}__"
    held = {str(n) for n in (*da.dims, *da.coords)}
    stored = {n: n.removeprefix(prefix) for n in held if n.startswith(prefix) and n.removeprefix(prefix) not in held}
    stored |= {HOLDS + n: HOLDS + name for n, name in stored.items() if HOLDS + n in held}
    return da.rename(stored) if stored else da


def frozen_network(container):
    """The network the run that wrote *container* froze beside it (:func:`network_companion_path`), loaded where it stands."""
    from tvbo.specify.sources.network_io import load_network

    companion = network_companion_path(container)
    if not companion.is_file():
        raise ValueError(
            f"{Path(container).name}: its run wrote no network beside it ({companion.name}), so a `network.` output has nothing to read. A single-node run writes none, an analysis result is no run, and a run written before its network was frozen under that name gains one when it runs again."
        )
    return load_network(companion)


def _run_network(container, name: str, trial=None):
    """``network.<name>`` of the run that wrote *container*: what the network it froze (:func:`frozen_network`) delivers as *name* (:func:`tvbo.specify.sources.cohort.network_array`), such as ``weight``, ``positions``, ``instrength`` or ``nodes.<attribute>``.

    A network that takes a layer or a transform argument through a ``used:`` reference is frozen with the reference, not with what the run read, so it is refused: reading it would read that source as it is now. On a network realised anew for each trial the companion holds trial 0's realisation, so what can differ from trial to trial, the weights, the tract lengths and the in-strength, is served only to a read whose *trial* is the one it holds and refused otherwise (:func:`tvbo.specify.sources.param_io.refuse_per_trial_read`); the node data every trial shares is served.
    """
    from tvbo.specify.sources.cohort import network_array
    from tvbo.specify.sources.param_io import refuse_per_trial_read

    net, companion = frozen_network(container), network_companion_path(container).name
    references = net.declared_references()
    if references:
        raise ValueError(
            f"{companion}: the network its run froze takes {'; '.join(map(reference_text, references))} when it is bound to a run, and keeps the reference rather than what the run read, so `network.{name}` is not read from it; read that source where it is kept."
        )
    refuse_per_trial_read(net, name, companion, trial)
    return network_array(net, name, companion)


def _run_parameter(container, ds, name: str):
    """``dynamics.<name>`` of the run that wrote *container*, open as *ds*: the value its recipe declares for parameter *name* (:func:`run_dynamics`), as a 0-d ``DataArray``.

    Only a value the run held is answered. A parameter the run varied is refused, naming where its values are: under a name of its own in *ds* (an axis or coordinate a sweep or a continuation ran along, named ``<Model>.<name>`` or ``<name>``, an ``estimate__`` an algorithm tuned, an optimization's ``__fitted__`` value), a ``distribution`` it is drawn from, or the nodes of the network the run froze (``network.nodes.<name>``).
    """
    import xarray as xr

    from tvbo.specify.records import normalize_params
    from tvbo.specify.sources.param_io import resolve_network_node

    where = Path(container).name
    declared = normalize_params(run_dynamics(str(container)).get("parameters"))
    if name not in declared:
        raise KeyError(f"{where}: the run's dynamics declares no parameter {name!r}; it declares {sorted(declared)}.")
    record = declared[name]
    fits = [k for k in ds.data_vars if str(k).startswith("estimate__") or "__fitted__" in str(k)]
    recorded = sorted(
        {str(k) for k in [*ds.sizes, *ds.coords, *fits] if str(k).rsplit("__", 1)[-1].rsplit(".", 1)[-1] == name}
    )
    varied = [f"`{k}`" for k in recorded]
    if record.get("distribution") is not None:
        varied.append("its `distribution`")
    if network_companion_path(container).is_file() and resolve_network_node(frozen_network(container), name) is not None:
        varied.append(f"`network.nodes.{name}`")
    if varied:
        raise ValueError(
            f"{where}: the run did not hold {name!r} at the one value its recipe declares; its values are in {', '.join(varied)}."
        )
    value = record.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: the run's recipe declares {value!r} for {name!r}, not one number.")
    return xr.DataArray(float(value), name=name)
