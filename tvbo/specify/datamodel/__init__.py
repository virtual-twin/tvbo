"""TVB-O Data Model.

Generated from the LinkML schema as `tvbo.specify.datamodel.pydantic`, which this package re-exports.

Usage:
    from tvbo.specify.datamodel import Dynamics, Parameter, Equation
"""

import sys

from tvbo.specify.datamodel import pydantic as _pydantic
from tvbo.specify.datamodel.pydantic import UnitEnum
from tvbo.specify.units import normalize_unit as _normalize_unit

from tvbo.specify.datamodel.pydantic import *  # noqa: F401, F403


def _unit_from_alias(cls, value):
    """`UnitEnum("mV/ms")` is `UnitEnum.mV_per_ms`: a curated unit under any spelling `normalize_unit` knows; an uncurated one is no member."""
    canonical = _normalize_unit(value) if isinstance(value, str) else None
    return cls(canonical) if canonical and canonical != value else None


UnitEnum._missing_ = classmethod(_unit_from_alias)
UnitEnum.__str__ = lambda self: self.value

tvbo_datamodel = tvbopydantic = _pydantic
"""The runtime form under the names earlier releases imported it by."""
sys.modules["tvbo.specify.datamodel.tvbo_datamodel"] = _pydantic
sys.modules["tvbo.specify.datamodel.tvbopydantic"] = _pydantic
