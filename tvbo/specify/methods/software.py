#
# Module: behaviour/software.py
#
# Author: Leon Martin
# Copyright © 2024 Charité Universitätsmedizin Berlin.
# Licensed under the EUPL-1.2
#
"""What a ``SimulationTool`` database entry does: its factory constructors, and its own unit vocabulary.

A tool's unit vocabulary is a fact about the tool. LEMS calls ``Hz`` a ``per_time`` quantity and writes it ``per_s``; nothing else need agree, and the same unit means the same thing regardless. Keeping the vocabulary on the tool's own database entry is what lets a second backend declare its own without touching a shared table — and what retired ``PhysicalDimension``, which was LEMS's dimension names restated in TVBO's schema as though they were universal.

A tool's record also declares the backends TVBO runs or emits through it (`backends`), each with the tasks it performs and the capabilities it provides. `Backend.of` selects one by key or alias, and that list is what an experiment's needs are held against (`tvbo.specify.elaboration.features.refuse_unsupported`).
"""

from __future__ import annotations

from functools import cache

from tvbo.specify.methods._runtime import Catalogued


class SimulationToolMethods(Catalogued):
    """A software tool's database entry, with its code-generation capabilities."""

    @classmethod
    def for_format(cls, format_key: str):
        """The tool that declares the backend *format_key* names, or `None` if no entry does.

        `None` rather than a raise: most export formats are no tool's backend, and a caller asking how a tool spells a unit wants the same answer, "it does not say", whether the entry is absent or merely silent.
        """
        entry = _backend_index().get(format_key.lower())
        return None if entry is None else _tool_at(entry[0])

    def dimension_of(self, unit) -> str:
        """This tool's name for the dimension of *unit*, or `"none"`.

        `"none"` is LEMS's own spelling of dimensionless, and is what a tool that has no dimension for the unit must be told.
        """
        entry = self._unit_entry(unit)
        return getattr(entry, "dimension", None) or "none"

    def symbol_of(self, unit) -> str:
        """This tool's spelling of *unit* itself, or `""` to write the value bare."""
        entry = self._unit_entry(unit)
        return getattr(entry, "symbol", None) or ""

    def _unit_entry(self, unit):
        """This tool's entry for *unit*, or ``None`` when it declares none."""
        if unit is None or not self.units:
            return None
        return self.units.get(str(getattr(unit, "text", unit)).strip())


class BackendMethods:
    """One backend of a tool's record: the name it is selected by, the tasks it performs and the capabilities it provides."""

    @classmethod
    def find(cls, name: str):
        """The backend *name* selects, by key or alias, or `None` when no curated tool declares one of that name."""
        entry = _backend_index().get(str(name).lower())
        return None if entry is None else _tool_at(entry[0]).backends[entry[1]]

    @classmethod
    def of(cls, name: str):
        """The backend *name* selects, by key or alias.

        Raises:
            ValueError: No curated tool declares a backend of that name.
        """
        backend = cls.find(name)
        if backend is None:
            raise ValueError(f"Unknown backend {name!r}. Known: {', '.join(b.key for b in cls.every())}.")
        return backend

    @classmethod
    def every(cls) -> list:
        """Every backend the curated tools declare, tool by tool in the order of the tools' names, each tool's backends in the order its record declares them."""
        return [_tool_at(path).backends[key] for path, key in dict.fromkeys(_backend_index().values())]

    @property
    def integrates(self) -> bool:
        """Whether this backend integrates an experiment in time, one of the integration tasks being among those it performs."""
        return any(task.endswith("Integration") for task in self.performs)

    def can_vectorize(self, axis_kind: str) -> bool:
        """Whether a sweep axis of *axis_kind* (a `SweepAxisKind`) stays inside one invocation of this backend."""
        return axis_kind in self.vectorizes

    def steps_by(self, method: str) -> bool:
        """Whether this backend integrates by *method*, a canonical name: one of `integrates_by` or `solvers`, any solver where it provides DifferentialEquations.jl's, and any at all where it states none."""
        return not self.integrates_by or method in {*self.integrates_by, *self.solvers} or "DiffEqIntegrators" in self.supports


@cache
def _backend_index() -> dict[str, tuple[str, str]]:
    """Backend key or alias → the path of the tool record that declares it and the backend's key there, inserted tool by tool in the order of the tools' names.

    Read as plain YAML, because loading all 60-odd records as models would cost seconds to answer a question about one of them.

    Raises:
        ValueError: Two backends claim one name.
    """
    from tvbo.explore.database import database_dir
    from tvbo.specify.sources.yaml_loader import load_as_dict

    index: dict[str, tuple[str, str]] = {}
    for path in sorted(database_dir("SimulationTool").rglob("*.yaml"), key=lambda path: path.stem.casefold()):
        if path.stem.startswith("_"):
            continue
        for key, backend in (load_as_dict(path).get("backends") or {}).items():
            entry = (str(path), key)
            for name in (key, *((backend or {}).get("aliases") or ())):
                if index.setdefault(name.lower(), entry) != entry:
                    raise ValueError(f"the backend name {name!r} is declared by {index[name.lower()][0]} and by {path}")
    return index


@cache
def _tool_at(path: str):
    """The tool record at *path*, loaded once per process: a database file does not change within one."""
    from tvbo.specify.datamodel import SimulationTool

    return SimulationTool.from_file(path)
