"""Quantities as Brian2 writes them."""

from __future__ import annotations

# Unit strings that denote a dimensionless (unitless) parameter.
DIMENSIONLESS_UNITS = frozenset({"", "1", "dimensionless", "none"})


def unit_of(param):
    """Lower-cased unit string of a ``(value, unit)`` parameter tuple ('' if unitless)."""
    try:
        return str(param[1]).strip().lower()
    except (TypeError, IndexError):
        return ""


# TVBO unit name -> Brian2 unit name (as it appears in a generated script). A unit absent here is rejected (fail loud) rather than silently dropped.
_UNIT_TO_BRIAN2 = {
    "nS": "nS",
    "pS": "psiemens",
    "uS": "usiemens",
    "siemens": "siemens",
    "mV": "mV",
    "V": "volt",
    "volt": "volt",
    "ms": "ms",
    "s": "second",
    "us": "usecond",
    "second": "second",
    "nF": "nF",
    "pF": "pfarad",
    "uF": "ufarad",
    "farad": "farad",
    "nA": "nA",
    "pA": "pamp",
    "amp": "amp",
    "Hz": "Hz",
    "kHz": "kHz",
    "per_ms": "1/ms",
    "per_s": "1/second",
    "dimensionless": "",
    "": "",
}


# Brian2 unit name -> the base unit that annotates an equation in it (an `Equations` line takes base units only).
_BASE_UNIT = {
    **dict.fromkeys(("nS", "psiemens", "usiemens", "siemens"), "siemens"),
    **dict.fromkeys(("mV", "volt"), "volt"),
    **dict.fromkeys(("ms", "second", "usecond"), "second"),
    **dict.fromkeys(("nF", "pfarad", "ufarad", "farad"), "farad"),
    **dict.fromkeys(("nA", "pamp", "amp"), "amp"),
    **dict.fromkeys(("Hz", "kHz", "1/ms", "1/second"), "Hz"),
    "": "1",
}


def _brian2_unit(unit):
    """Brian2 unit expression for a TVBO unit name, or raise for an unknown one."""
    if unit not in _UNIT_TO_BRIAN2:
        raise ValueError(f"Brian2 backend has no unit mapping for {unit!r}; add it to _UNIT_TO_BRIAN2.")
    return _UNIT_TO_BRIAN2[unit]


def base_unit(unit):
    """The Brian2 unit that annotates the equation of a variable declared in *unit*: ``mV`` gives ``volt``, a dimensionless one ``1``."""
    return _BASE_UNIT[_brian2_unit(unit)]


def brian2_const(value, unit):
    """A Brian2 constant literal for a script, e.g. ``0.2 * nS`` or ``0.5 / ms``."""
    bu = _brian2_unit(unit)
    if not bu:
        return f"{value}"
    if bu.startswith("1/"):
        return f"{value} / {bu[2:]}"
    return f"{value} * {bu}"


def dict_literal(entries):
    """A dict literal for a script, ``{'key': value, ...}``, each value written as the code it already is."""
    return "{" + ", ".join(f"'{k}': {v}" for k, v in entries) + "}"


def ns_literal(ns):
    """A namespace ``{name: (value, unit)}`` as a script literal of Brian2 constants."""
    return dict_literal((k, brian2_const(v, u)) for k, (v, u) in ns.items())


def monitor_literal(populations):
    """The script's spike monitors of *populations*, as ``{'pop': mon_pop, ...}``."""
    return dict_literal((p, f"mon_{p}") for p in populations)
