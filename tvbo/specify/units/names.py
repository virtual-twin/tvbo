"""The unit an annotation written in free text stands for, by its name in the schema."""

import re

_LEGACY_TO_ENUM = {
    # Time
    "s": "s",
    "sec": "s",
    "second": "s",
    "ms": "ms",
    "millisecond": "ms",
    "us": "us",
    "microsecond": "us",
    # Rates
    "s^-1": "per_s",
    "s**-1": "per_s",
    "per_s": "per_s",
    "per_second": "per_s",
    "1/s": "per_s",
    "ms^-1": "per_ms",
    "ms**-1": "per_ms",
    "per_ms": "per_ms",
    "per_millisecond": "per_ms",
    "1/ms": "per_ms",
    "Hz": "Hz",
    "hz": "Hz",
    "hertz": "Hz",
    "kHz": "kHz",
    "khz": "kHz",
    "kilohertz": "kHz",
    # Voltage
    "V": "V",
    "volt": "V",
    "mV": "mV",
    "mv": "mV",
    "millivolt": "mV",
    "mV^-1": "per_mV",
    "mV**-1": "per_mV",
    "per_mV": "per_mV",
    "per_millivolt": "per_mV",
    "mV*ms^-1": "mV_per_ms",
    "mV/ms": "mV_per_ms",
    "mV_per_ms": "mV_per_ms",
    "millivolt_per_millisecond": "mV_per_ms",
    "mV/s": "mV_per_s",
    "mV*s^-1": "mV_per_s",
    "mV_per_s": "mV_per_s",
    "millivolt_per_second": "mV_per_s",
    "mV2_per_ms3": "mV2_per_ms3",
    # Current
    "A": "A",
    "ampere": "A",
    "nA": "nA",
    "nanoampere": "nA",
    "pA": "pA",
    "picoampere": "pA",
    "uA_per_cm2": "uA_per_cm2",
    "uA/cm2": "uA_per_cm2",
    "uA/cm^2": "uA_per_cm2",
    "uA/cm**2": "uA_per_cm2",
    "uA/cm²": "uA_per_cm2",
    "µA/cm2": "uA_per_cm2",
    "µA/cm²": "uA_per_cm2",
    # Capacitance
    "pF": "pF",
    "picofarad": "pF",
    "nF": "nF",
    "nanofarad": "nF",
    "uF_per_cm2": "uF_per_cm2",
    "uF/cm2": "uF_per_cm2",
    "uF/cm^2": "uF_per_cm2",
    "uF/cm**2": "uF_per_cm2",
    "uF/cm²": "uF_per_cm2",
    "µF/cm2": "uF_per_cm2",
    "µF/cm²": "uF_per_cm2",
    # Conductance
    "nS": "nS",
    "nanosiemens": "nS",
    "uS": "uS",
    "microsiemens": "uS",
    "pS": "pS",
    "picosiemens": "pS",
    "S_per_cm2": "S_per_cm2",
    "S/cm2": "S_per_cm2",
    "S/cm^2": "S_per_cm2",
    "S/cm**2": "S_per_cm2",
    "S/cm²": "S_per_cm2",
    "mS_per_cm2": "mS_per_cm2",
    "mS/cm2": "mS_per_cm2",
    "mS/cm^2": "mS_per_cm2",
    "mS/cm**2": "mS_per_cm2",
    "mS/cm²": "mS_per_cm2",
    "S_per_m2": "S_per_m2",
    "S/m2": "S_per_m2",
    "S/m^2": "S_per_m2",
    "S/m**2": "S_per_m2",
    "S/m²": "S_per_m2",
    "nS_per_mV": "nS_per_mV",
    "nS/mV": "nS_per_mV",
    # Charge (inverse)
    "nC^-1": "per_nC",
    "(nC)^-1": "per_nC",
    "per_nC": "per_nC",
    "per_nanocoulomb": "per_nC",
    "(pC)^-1": "per_pC",
    "pC^-1": "per_pC",
    "per_pC": "per_pC",
    "per_picocoulomb": "per_pC",
    # Concentration
    "mol.m**-3": "mol_per_m3",
    "mol/m**3": "mol_per_m3",
    "mol/m^3": "mol_per_m3",
    "mol/m3": "mol_per_m3",
    "mol_per_m3": "mol_per_m3",
    "mole_per_cubic_metre": "mol_per_m3",
    "mol/cm**3": "mol_per_cm3",
    "mol/cm^3": "mol_per_cm3",
    "mol/cm3": "mol_per_cm3",
    "mol/cm³": "mol_per_cm3",
    "mol_per_cm3": "mol_per_cm3",
    "mole_per_cubic_centimetre": "mol_per_cm3",
    "mMol/m**3": "mmol_per_m3",
    "mMol/m^3": "mmol_per_m3",
    "mmol/m**3": "mmol_per_m3",
    "mmol/m3": "mmol_per_m3",
    "mM": "mol_per_m3",
    "mmol_per_m3": "mmol_per_m3",
    "millimole_per_cubic_metre": "mmol_per_m3",
    "mol_per_m_per_A_per_s": "mol_per_m_per_A_per_s",
    "mol/m/A/s": "mol_per_m_per_A_per_s",
    # Volume
    "umeter**3": "um3",
    "um^3": "um3",
    "um**3": "um3",
    "um3": "um3",
    "cubic_micrometre": "um3",
    # Length
    "m": "m",
    "metre": "m",
    "mm": "mm",
    "millimetre": "mm",
    "cm": "cm",
    "centimetre": "cm",
    # Velocity
    "m/s": "m_per_s",
    "m_per_s": "m_per_s",
    "mm/ms": "mm_per_ms",
    "mm_per_ms": "mm_per_ms",
    # Gain / compound
    "Hz/nA": "Hz_per_nA",
    "Hz_per_nA": "Hz_per_nA",
    "n/C": "per_nC",
    # Conductivity / permeability
    "S/m": "S_per_m",
    "S_per_m": "S_per_m",
    "H/m": "H_per_m",
    "H_per_m": "H_per_m",
    # Resistance
    "ohm": "ohm",
    "Ω": "ohm",
    "Mohm": "Mohm",
    "MΩ": "Mohm",
    "kohm_cm": "kohm_cm",
    "kohm.cm": "kohm_cm",
    "kohm·cm": "kohm_cm",
    # Temperature
    "degC": "degC",
    "degree_Celsius": "degC",
    "°C": "degC",
    # Angular
    "rad": "rad",
    "radian": "rad",
    "rad/s": "rad_per_s",
    "rad_per_s": "rad_per_s",
    "radian_per_second": "rad_per_s",
    "rad/ms": "rad_per_ms",
    "rad_per_ms": "rad_per_ms",
    "radian_per_millisecond": "rad_per_ms",
    # Mass
    "kg": "kg",
    "kilogram": "kg",
    "kg/s": "kg_per_s",
    "kg_per_s": "kg_per_s",
    "kg/s^2": "N_per_m",
    "kg/s**2": "N_per_m",
    "kg/s²": "N_per_m",
    # Acceleration
    "m/s²": "m_per_s2",
    "m/s^2": "m_per_s2",
    "m/s**2": "m_per_s2",
    "m_per_s2": "m_per_s2",
    # Force / stiffness
    "N/m": "N_per_m",
    "N_per_m": "N_per_m",
    # Time squared
    "s²": "s2",
    "s^2": "s2",
    "s**2": "s2",
    "s2": "s2",
    # Per-unit (power systems)
    "p.u.": "per_unit",
    "per_unit": "per_unit",
    "pu": "per_unit",
    # Dimensionless
    "dimensionless": "dimensionless",
    "1": "dimensionless",
    "": "dimensionless",
    "unitless": "dimensionless",
    "%": "percent",
    "percent": "percent",
    "a.u.": "arbitrary_unit",
    "arbitrary": "arbitrary_unit",
    "arbitrary_unit": "arbitrary_unit",
    "r": "dimensionless",
    "r_pearson": "dimensionless",
}


_SUPERSCRIPT_TO_ASCII = str.maketrans(
    {
        "⁰": "0",
        "¹": "1",
        "²": "2",
        "³": "3",
        "⁴": "4",
        "⁵": "5",
        "⁶": "6",
        "⁷": "7",
        "⁸": "8",
        "⁹": "9",
        "⁻": "-",
    }
)


_UNIT_EQUIVALENTS = {
    "kg_per_s2": "N_per_m",
}
"""Composed candidate -> the curated unit it is *exactly* equal to.

A row here and in `_LEGACY_TO_ENUM` states that two spellings are the same
quantity, which makes every row checkable: `tests/test_unit_aliases.py` composes
each one from the vendored facts and refuses a ratio other than 1. Six rows that
dropped a milli prefix from a denominator survived until that check was written.
"""


def _clean_unit_text(raw):
    text = str(raw).strip().translate(_SUPERSCRIPT_TO_ASCII)
    text = text.replace("µ", "u").replace("μ", "u")
    text = text.replace("−", "-")
    text = text.replace("·", "*").replace("×", "*")
    text = re.sub(r"\s+per\s+", "/", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"([A-Za-z0-9)])(-\d+)", r"\1^\2", text)
    return text.replace("**", "^")


def _unit_part_to_key(part):
    part = part.strip("()")
    match = re.fullmatch(r"([A-Za-z]+)(?:\^?(-?\d+))?", part)
    if not match:
        return part
    base, exponent = match.groups()
    if exponent in (None, "1"):
        return base
    if exponent.startswith("-"):
        return None
    return f"{base}{exponent}"


def _resolve_unit_candidate(candidate):
    if candidate in _LEGACY_TO_ENUM.values():
        return candidate
    return _UNIT_EQUIVALENTS.get(candidate)


def _slash_unit_to_enum(text):
    parts = text.split("/")
    if len(parts) < 2:
        return None

    numerator = _unit_part_to_key(parts[0])
    denominator = [_unit_part_to_key(part) for part in parts[1:]]
    if any(part is None for part in denominator):
        return None

    if numerator == "1":
        candidate = "per_" + "_per_".join(denominator)
    else:
        candidate = numerator + "_per_" + "_per_".join(denominator)
    return _resolve_unit_candidate(candidate)


def _product_unit_to_enum(text):
    parts = text.split("*")
    if len(parts) < 2:
        return None

    numerator = []
    denominator = []
    for part in parts:
        if "^-" in part:
            base, exponent = part.split("^-", 1)
            key = _unit_part_to_key(f"{base}^{exponent}")
            if key is None:
                return None
            denominator.append(key)
        else:
            key = _unit_part_to_key(part)
            if key is None:
                return None
            numerator.append(key)

    if not denominator:
        return None
    candidate = "_".join(numerator) + "_per_" + "_per_".join(denominator)
    return _resolve_unit_candidate(candidate)


def normalize_unit(raw):
    """Convert a legacy free-text unit string to a UnitEnum value name.

    Accepts abbreviations, full names, slash notation, and exponent notation.
    Returns ``None`` if the string cannot be mapped — which is the answer for a unit that is real but uncurated, such as ``kg/ms^2``: the slot records it as written rather than rounding it to the nearest curated name it is not equal to.

    >>> normalize_unit("mV")
    'mV'
    >>> normalize_unit("millivolt")
    'mV'
    >>> normalize_unit("ms^-1")
    'per_ms'
    >>> normalize_unit("kg/s^2")
    'N_per_m'
    >>> normalize_unit(None)
    """
    if raw is None:
        return None
    raw = str(raw).strip()
    if not raw:
        return None
    direct = _LEGACY_TO_ENUM.get(raw)
    if direct:
        return direct

    cleaned = _clean_unit_text(raw)
    direct = _LEGACY_TO_ENUM.get(cleaned)
    if direct:
        return direct
    if cleaned in _LEGACY_TO_ENUM.values():
        return cleaned

    return _slash_unit_to_enum(cleaned) or _product_unit_to_enum(cleaned)
