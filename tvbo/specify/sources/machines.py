"""On which machine each cell of an array was computed."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from tvbo.specify.sources.labelled import CELL_MACHINE, MACHINE_PER_CELL, cell_label, cell_labels


def on_one_machine(da, names: list):
    """*da*, a timing record whose cells name their machines in the coordinates *names* (:data:`CELL_MACHINE`), as the record of the one machine class the cells it reads were timed on, as a gather of cells of one class stores it: that class as its attributes, with the ``host`` where every one of those cells names the same, and those coordinates dropped.

    Raises:
        ValueError: The cells it reads were timed on different classes, which the read would set side by side; it names two classes and a cell of each.
    """
    from tvbo.specify.sources.machines import machine_attrs, one_class

    classes = _cells_by_class(da, names)
    one_class(
        f"cross-experiment sourcing: {da.name!r}",
        classes,
        "select the cells of one machine class with `sel`, map the analysis over the cells (`apply_on_dimension`), or compare machines by stacking the records along a declared axis (`stack`), which labels each with its machine.",
    )
    one = da.drop_vars(names).copy(deep=False)
    del one.attrs[MACHINE_PER_CELL]
    one.attrs |= machine_attrs(next(iter(classes.values()))) if classes else {}
    hosts = set(da.coords[f"{CELL_MACHINE}host"].values.flat) if f"{CELL_MACHINE}host" in da.coords else {""}
    if len(hosts) == 1 and "" not in hosts:
        one.attrs["host"] = str(hosts.pop())
    return one


def _cells_by_class(da, names: list) -> dict:
    """The machine class of the first cell of *da* timed on each, keyed by that cell's label, the machines read from the coordinates *names* (:data:`CELL_MACHINE`) and their class as :func:`tvbo.specify.sources.machines.machine_class` reads it; a cell that names no CPU is no timing record and left out."""
    import numpy as np

    from tvbo.specify.sources.machines import machine_class

    marks = da.coords[names[0]]
    first: dict[tuple, int] = {}
    for at in range(marks.size):
        machine = {str(name)[len(CELL_MACHINE) :]: str(da.coords[name].values.flat[at]) for name in names}
        if machine.get("cpu_model"):
            first.setdefault(machine_class(machine), at)
    return {
        f"the cell at {cell_label(cell_labels(da, dict(zip(marks.dims, np.unravel_index(at, marks.shape), strict=True))))}": machine
        for machine, at in first.items()
    }


def joined_attrs(attrs: Sequence[Mapping], context=None) -> dict:
    """The attributes of cells joined into one array, in a gather of pinned cells (:func:`tvbo.run.results.shards.reassemble_experiment_results`), a read of a per-subject cohort (:func:`resolve_dataref`) and the grid of an analysis computed cell by cell (:func:`tvbo.run.analysis.mapping.product_grid`): those every cell gives with the same value, compared as xarray's ``drop_conflicts`` compares them, so the array names a machine class only where every cell names that one and a host only where every cell names the same one. It is the ``combine_attrs`` xarray joins them with, which hands it the *attrs* of each cell and a *context* it does not read."""
    from xarray.core.utils import equivalent

    first, *rest = attrs or [{}]
    return {
        key: value for key, value in first.items() if all(key in other and equivalent(other[key], value) for other in rest)
    }


def machines_apart(cells: list[list]) -> list[dict]:
    """The machine each of *cells*, the variables of each of the cells about to be joined, names in its timing record (``{field: value}``, :func:`tvbo.run.timing.machine`, empty for a cell that names none), where they name more than one class (:func:`tvbo.specify.sources.machines.machine_of`), a cell that names none counting as a class of its own beside one that names one: that machine is then taken off each variable of the record in place and the variable marked :data:`MACHINE_PER_CELL`, for the joined cells to name each one's in their coordinates (:func:`with_cell_machines`). Empty, and every variable untouched, where every cell names one class or none does, the join keeping that class as the record's attributes."""
    from tvbo.specify.sources.machines import MACHINE, machine_of

    records = [[variable for variable in cell if machine_of(variable) is not None] for cell in cells]
    if len({machine_of(record[0]) if record else None for record in records}) < 2:
        return []
    fields = ("host", *MACHINE)
    machines = [
        {field: str(record[0].attrs[field]) for field in fields if field in record[0].attrs} if record else {}
        for record in records
    ]
    timed = {variable.name for record in records for variable in record}
    for variable in (variable for cell in cells for variable in cell if variable.name in timed):
        for field in fields:
            variable.attrs.pop(field, None)
        variable.attrs[MACHINE_PER_CELL] = 1
    return machines


def with_cell_machines(grid, machines: list, positions: Sequence[Mapping[str, int]]):
    """*grid* with the machine each of its cells' timing record named (*machines*, :func:`machines_apart`), the cell at each of *positions* (``{axis: index}``), as the ``cell_machine__`` coordinates (:data:`CELL_MACHINE`) over those axes, a field empty where a cell names none; *grid* unchanged without machines."""
    import numpy as np

    if not machines:
        return grid
    dims = list(positions[0])
    coords = {}
    for field in sorted({field for machine in machines for field in machine}):
        values = np.full([grid.sizes[d] for d in dims], "", dtype=object)
        for machine, at in zip(machines, positions, strict=True):
            values[tuple(at[d] for d in dims)] = machine.get(field, "")
        coords[f"{CELL_MACHINE}{field}"] = (dims, values)
    return grid.assign_coords(coords)


def with_own_machines(parts: list) -> tuple[list, list[str]]:
    """*parts*, the records of a per-subject cohort's subjects about to be stacked along ``subject``, each naming each of its cells' machine in the ``cell_machine__`` coordinates (:data:`CELL_MACHINE`) where any of them is a gather of cells of several machine classes that names them so, and the names of those coordinates, for the stack to join them along ``subject`` and the axes that gather names them along. A part of one class names its record's machine for each of its cells, taken off its attributes, the stack spreading it along an axis the part does not hold, as a run of the whole sweep in one job holds none, and a part that is no timing record names none; *parts* are returned as they are, and no names, where none is such a gather."""
    import numpy as np

    from tvbo.specify.sources.machines import MACHINE

    held = sorted({str(name) for part in parts for name in part.coords if str(name).startswith(CELL_MACHINE)})
    if not held:
        return parts, []
    dims = next(part.coords[name].dims for part in parts for name in held if name in part.coords)
    owns = [{field: str(part.attrs.pop(field)) for field in ("host", *MACHINE) if field in part.attrs} for part in parts]
    names = sorted({*held, *(f"{CELL_MACHINE}{field}" for own in owns for field in own)})
    for part, own in zip(parts, owns, strict=True):
        if own:
            part.attrs[MACHINE_PER_CELL] = 1
    filled = []
    for part, own in zip(parts, owns, strict=True):
        held = [d for d in dims if d in part.dims]
        machine = {
            name: (held, np.full([part.sizes[d] for d in held], own.get(name[len(CELL_MACHINE) :], ""), dtype=object))
            for name in names
            if name not in part.coords
        }
        filled.append(part.assign_coords(machine))
    return filled, names


def refuse_machines_along(da, dim: str, where: str) -> None:
    """Raise, naming *where*, where *da*, a timing record whose cells name their machines (:data:`CELL_MACHINE`), holds cells of different machine classes along *dim* at any one cell of its other axes: the check a reader runs before it reduces the cells along *dim* together, as an equation's ``aggregate`` over an axis it maps over does (:func:`tvbo.run.analysis.equations.per_cell`). Anything else passes."""
    from itertools import product

    from tvbo.specify.sources.machines import one_class

    names = [name for name in getattr(da, "coords", ()) if str(name).startswith(CELL_MACHINE)]
    if not names or MACHINE_PER_CELL not in da.attrs or dim not in da.coords[names[0]].dims:
        return
    others = [d for d in da.coords[names[0]].dims if d != dim]
    for at in product(*(range(da.sizes[d]) for d in others)):
        one_class(
            where,
            _cells_by_class(da.isel(dict(zip(others, at, strict=True))), names),
            f"aggregate over {dim!r} only cells timed on one machine class, or compare machines by stacking the records along a declared axis (`stack`), which labels each with its machine.",
        )


MACHINE = ("cpu_model", "gpu_model")
"""The attributes of a timing record that name the class of machine it was timed on (:func:`tvbo.run.timing.machine`), which timings are comparable within; its ``host`` is kept beside them and never compared, since nodes of one class and a laptop whose host name changed are one machine to compare on."""


def machine_of(value) -> tuple | None:
    """The machine class a timing record names (:data:`MACHINE`), ``None`` for a value that names none, which is no timing record."""
    attrs = getattr(value, "attrs", None) or {}
    return machine_class(attrs) if "cpu_model" in attrs else None


def machine_class(machine: Mapping) -> tuple:
    """The machine class (:data:`MACHINE`) that *machine*, the attributes of a timing record or a machine's fields (:func:`tvbo.run.timing.machine`), names."""
    return tuple(str(machine.get(field, "")) for field in MACHINE)


def machine_attrs(machine: tuple) -> dict:
    """The attributes a timing record of the class *machine* (:func:`machine_class`) carries, the fields it names."""
    return {field: value for field, value in zip(MACHINE, machine, strict=True) if value}


def one_class(where: str, classes: Mapping, remedy: str) -> None:
    """Refuse, naming the first two and *remedy*, different machine classes among *classes*, the class each timing record names (:func:`machine_class`) keyed by what names the record, ``None`` for a value that is no timing record."""
    machines = {}
    for label, machine in classes.items():
        if machine is not None:
            machines.setdefault(machine, label)
    if len(machines) > 1:
        (first, a), (second, b) = list(machines.items())[:2]
        raise ValueError(
            f"{where}: sets side by side timing records of different machines, {a} from {' / '.join(filter(None, first))} and {b} from {' / '.join(filter(None, second))}; {remedy}"
        )
