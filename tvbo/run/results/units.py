"""The unit of each quantity a result container holds, as the study that computed it declares it.

A run stores numbers. What they are counted in is declared elsewhere (`tvbo.specify.units.declared`): a parameter's, a state's or an observation's ``unit``, the clock's ``unit`` on the ``integration``, an analysis's ``units``. The writers put that declaration on the stored array as its ``units`` attribute (:func:`with_units`), so a container says what its numbers mean, and a figure or a report reads it back with :func:`unit_of` instead of being told.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from tvbo.specify.records import as_list, slot_of
from tvbo.specify.units.declared import analysis_units, experiment_units, members, stated_unit


def named_unit(units: dict, name: str) -> str | None:
    """The unit *units* gives the stored array or coordinate *name*, looked up by the quantity its name ends in: ``optimization__fit__observation__rate`` is the observation ``rate``, ``K[0]`` an entry of ``K``, and a coupling's parameter is found with the coupling's name before it or without. A raster's spike times (``spikes__<population>__t``) are written in milliseconds by every backend that records them."""
    if name.startswith("spikes__"):
        return "ms" if name.endswith("__t") else None
    quantity = re.sub(r"\[.*\]$", "", name.rsplit("__", 1)[-1])
    return units[quantity] if quantity in units else units.get(quantity.rsplit(".", 1)[-1])


def with_units(dataset, units: dict):
    """*dataset* with the ``units`` attribute of each array and coordinate *units* has a unit for (:func:`named_unit`); the others keep the attributes they came with."""
    stated = dataset.copy()
    for name in stated.variables:
        unit = named_unit(units, str(name))
        if unit:
            stated[name].attrs["units"] = unit
    return stated


def declaring_container(container, study) -> Path:
    """The path that tells which declaration answers for *container*: its own where it is on disk or in a study, else the container of the same experiment or analysis in the study that holds *study*, as for the path a workflow kit's rule will write, which lies in no study."""
    from tvbo.explore.database import stem_entities
    from tvbo.specify.sources.containers import AmbiguousContainerError, locate_exp_container
    from tvbo.specify.sources.study_layout import study_path, study_root

    path = Path(container)
    if path.is_file():
        return path
    if path.is_absolute():
        try:
            study_root(path)
            return path
        except FileNotFoundError:
            pass
    results = study_path("results", root=study)
    label = stem_entities(path.stem).get("exp")
    if label is None:
        return results / path.name
    try:
        return locate_exp_container(results, label)
    except (FileNotFoundError, AmbiguousContainerError):
        return results / path.name


@lru_cache(maxsize=64)
def _recipes(root: Path) -> list[dict]:
    """The parsed entry recipes of the study at *root* that declare experiments or analyses."""
    from tvbo.specify.sources.yaml_loader import load_as_dict

    parsed = (load_as_dict(str(entry)) for entry in sorted(root.glob("*.yaml")))
    return [recipe for recipe in parsed if isinstance(recipe, dict) and (recipe.get("experiments") or recipe.get("analyses"))]


@lru_cache(maxsize=256)
def _declared(container: Path) -> tuple[str, dict] | None:
    """``("experiment" | "analysis", its declaration)`` for what the study around *container* names it after, or ``None`` when the container is in no study or no recipe of it declares one of that name. The study is the nearest dataset above it with a recipe, since a results directory is a dataset of its own."""
    from tvbo.explore.database import stem_entities
    from tvbo.specify.sources.bids import entity_label
    from tvbo.specify.sources.containers import analysis_container_path
    from tvbo.specify.sources.study_layout import study_roots

    try:
        recipes = next(filter(None, map(_recipes, study_roots(container))), [])
    except FileNotFoundError:
        return None
    label = stem_entities(container.stem).get("exp")
    for recipe in recipes:
        for experiment in as_list(recipe.get("experiments")):
            if label is not None and isinstance(experiment, dict) and entity_label("exp", experiment.get("id")) == label:
                return "experiment", experiment
        for name, analysis in members(recipe, "analyses").items():
            if analysis_container_path(container.parent, name).name == container.name:
                return "analysis", analysis
    return None


@lru_cache(maxsize=256)
def _declared_units(container: str) -> dict:
    """``{name: unit}`` the study declares for what *container* holds: an experiment's from the recipe its run was frozen as with the study's own declaration over it, so a unit stated since the run counts, and an analysis's from its ``units``."""
    from tvbo.specify.sources.result_records import result_record

    path = Path(container)
    kind, declaration = _declared(path) or (None, {})
    if kind == "analysis":
        return analysis_units(declaration)
    stated = {name: unit for name, unit in experiment_units(declaration).items() if unit}
    return {**experiment_units(result_record(path) or {}), **stated}


@lru_cache(maxsize=256)
def _stored_units(container: str, _modified: int) -> dict:
    """``{name: unit}`` of the arrays *container* states a unit on, by the name each ends in; read once per version of the file."""
    import h5py

    with h5py.File(container) as stored:
        units = {name: array.attrs.get("units") for name, array in stored.items()}
    return {
        name.rsplit("__", 1)[-1]: unit.decode() if isinstance(unit, bytes) else str(unit)
        for name, unit in units.items()
        if unit is not None
    }


def _inputs(container: Path) -> list[Path]:
    """The containers beside *container* that the analysis which wrote it reads through its arguments."""
    from tvbo.specify.sources.containers import analysis_container_path, locate_exp_container

    kind, declaration = _declared(container) or (None, {})
    found = []
    for argument in members(declaration, "arguments").values() if kind == "analysis" else ():
        used = slot_of(argument, "used")
        experiment, analysis = slot_of(used, "experiment"), slot_of(used, "analysis")
        if analysis is not None:
            found.append(analysis_container_path(container.parent, analysis))
        elif experiment is not None:
            found.append(locate_exp_container(container.parent, experiment))
    return found


def unit_of(container, name: str) -> str | None:
    """The unit of the quantity *name* in the result *container*, or ``None`` when no one declared it.

    The array's own ``units`` attribute answers first. A container written without it, or not written yet, is answered by what its study declares (:func:`_declared_units`), and a coordinate an analysis took over from what it reads by that input.
    """
    path = Path(container)
    if path.is_file():
        stored = _stored_units(str(path), path.stat().st_mtime_ns)
        if name in stored:
            return stored[name]
    unit = named_unit(_declared_units(str(path)), name)
    if unit or not path.is_file() or name not in _axes(str(path)):
        return unit
    return next((unit for source in _inputs(path) if (unit := unit_of(source, name))), None)


@lru_cache(maxsize=256)
def _axes(container: str) -> frozenset:
    """The coordinates of the result *container*."""
    import xarray as xr

    with xr.open_dataset(container, engine="h5netcdf") as stored:
        return frozenset(map(str, stored.coords))


def declared_value(container, name: str) -> tuple[float, str | None]:
    """The number and the unit of the parameter *name* in the experiment whose run wrote *container*, as the recipe frozen beside it states them, or the study's own declaration before the run; an event's or a coupling's parameter is named ``<event>.<parameter>`` or ``<coupling>.<parameter>``.

    Raises:
        ValueError: If that recipe declares no number under *name*.
    """
    from tvbo.specify.sources.result_records import result_record

    recipe = result_record(container)
    if recipe is None:
        kind, declaration = _declared(Path(container)) or (None, {})
        recipe = declaration if kind == "experiment" else {}
    owner, _, parameter = str(name).rpartition(".")
    holders = [recipe.get("dynamics"), recipe.get("network")]
    if owner:
        holders = [members(recipe, "events").get(owner), members(recipe.get("network"), "coupling").get(owner)]
    for holder in holders:
        declared = members(holder, "parameters").get(parameter)
        if declared is not None and isinstance(value := slot_of(declared, "value"), (int, float)):
            return float(value), stated_unit(declared)
    raise ValueError(f"the recipe of {Path(container).name} declares no number for a parameter {name!r}")
