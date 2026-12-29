"""TVB-O Data Model.

Generated from the LinkML schema as `tvbo.specify.datamodel.pydantic`, which this package re-exports.

Usage:
    from tvbo.specify.datamodel import Dynamics, Parameter, Equation
"""

from tvbo.specify.datamodel.pydantic import *  # noqa: F401, F403
from tvbo.specify.datamodel.pydantic import UnitEnum
from tvbo.specify.units.names import normalize_unit as _normalize_unit


def _unit_from_alias(cls, value):
    """`UnitEnum("mV/ms")` is `UnitEnum.mV_per_ms`: a curated unit under any spelling `normalize_unit` knows; an uncurated one is no member."""
    canonical = _normalize_unit(value) if isinstance(value, str) else None
    return cls(canonical) if canonical and canonical != value else None


UnitEnum._missing_ = classmethod(_unit_from_alias)
UnitEnum.__str__ = lambda self: self.value
