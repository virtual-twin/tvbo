"""A unit written for a reader: in LaTeX, in UCUM or as its symbol."""

from functools import cache, lru_cache

from tvbo.specify.units import unit_facts, vendored
from tvbo.specify.units.names import normalize_unit

_UNIT_TO_LATEX = {
    # Time
    "s": r"\mathrm{s}",
    "ms": r"\mathrm{ms}",
    "us": r"\mathrm{\mu s}",
    # Rates / inverse time (pure inverse → negative exponent)
    "per_s": r"\mathrm{s}^{-1}",
    "per_ms": r"\mathrm{ms}^{-1}",
    "Hz": r"\mathrm{Hz}",
    "kHz": r"\mathrm{kHz}",
    # Voltage
    "V": r"\mathrm{V}",
    "mV": r"\mathrm{mV}",
    # Inverse voltage
    "per_mV": r"\mathrm{mV}^{-1}",
    # Voltage rates (fraction)
    "mV_per_ms": r"\frac{\mathrm{mV}}{\mathrm{ms}}",
    "mV_per_s": r"\frac{\mathrm{mV}}{\mathrm{s}}",
    "mV2_per_ms3": r"\frac{\mathrm{mV}^2}{\mathrm{ms}^3}",
    # Current
    "A": r"\mathrm{A}",
    "nA": r"\mathrm{nA}",
    "pA": r"\mathrm{pA}",
    "uA_per_cm2": r"\frac{\mathrm{\mu A}}{\mathrm{cm}^2}",
    "uA": r"\mathrm{\mu A}",
    # Capacitance
    "pF": r"\mathrm{pF}",
    "nF": r"\mathrm{nF}",
    "uF_per_cm2": r"\frac{\mathrm{\mu F}}{\mathrm{cm}^2}",
    "uF": r"\mathrm{\mu F}",
    # Conductance
    "nS": r"\mathrm{nS}",
    "uS": r"\mathrm{\mu S}",
    "mS": r"\mathrm{mS}",
    "pS": r"\mathrm{pS}",
    "S_per_cm2": r"\frac{\mathrm{S}}{\mathrm{cm}^2}",
    "mS_per_cm2": r"\frac{\mathrm{mS}}{\mathrm{cm}^2}",
    "S_per_m2": r"\frac{\mathrm{S}}{\mathrm{m}^2}",
    "nS_per_mV": r"\frac{\mathrm{nS}}{\mathrm{mV}}",
    # Resistance
    "ohm": r"\mathrm{\Omega}",
    "kohm": r"\mathrm{k\Omega}",
    "Mohm": r"\mathrm{M\Omega}",
    "kohm_cm": r"\mathrm{k\Omega\,cm}",
    # Charge (inverse)
    "per_nC": r"\mathrm{nC}^{-1}",
    "per_pC": r"\mathrm{pC}^{-1}",
    # Concentration
    "mol_per_m3": r"\frac{\mathrm{mol}}{\mathrm{m}^3}",
    "mol_per_cm3": r"\frac{\mathrm{mol}}{\mathrm{cm}^3}",
    "mmol_per_m3": r"\frac{\mathrm{mmol}}{\mathrm{m}^3}",
    "mol_per_m_per_A_per_s": r"\frac{\mathrm{mol}}{\mathrm{m}\,\mathrm{A}\,\mathrm{s}}",
    "mM": r"\mathrm{mM}",
    "M": r"\mathrm{M}",
    # Volume
    "um3": r"\mathrm{\mu m}^{3}",
    # Length
    "m": r"\mathrm{m}",
    "mm": r"\mathrm{mm}",
    "cm": r"\mathrm{cm}",
    # Velocity (fraction)
    "m_per_s": r"\frac{\mathrm{m}}{\mathrm{s}}",
    "mm_per_ms": r"\frac{\mathrm{mm}}{\mathrm{ms}}",
    # Gain / compound (fraction)
    "Hz_per_nA": r"\frac{\mathrm{Hz}}{\mathrm{nA}}",
    # Conductivity / permeability (fraction)
    "S_per_m": r"\frac{\mathrm{S}}{\mathrm{m}}",
    "H_per_m": r"\frac{\mathrm{H}}{\mathrm{m}}",
    # Angular rate (fraction)
    "rad_per_ms": r"\frac{\mathrm{rad}}{\mathrm{ms}}",
    "rad_per_s": r"\frac{\mathrm{rad}}{\mathrm{s}}",
    # Angle
    "rad": r"\mathrm{rad}",
    # Temperature
    "degC": r"^{\circ}\mathrm{C}",
    "K": r"\mathrm{K}",
    # Mass
    "kg": r"\mathrm{kg}",
    "kg_per_s": r"\frac{\mathrm{kg}}{\mathrm{s}}",
    # Acceleration (fraction)
    "m_per_s2": r"\frac{\mathrm{m}}{\mathrm{s}^2}",
    # Force / stiffness (fraction)
    "N_per_m": r"\frac{\mathrm{N}}{\mathrm{m}}",
    # Time squared
    "s2": r"\mathrm{s}^{2}",
    # Per-unit
    "per_unit": r"\mathrm{p.u.}",
    # Dimensionless
    "dimensionless": "",
    "percent": r"\%",
    "arbitrary_unit": r"\mathrm{a.u.}",
}


def unit_to_latex(unit):
    r"""Return a LaTeX string for the unit, suitable for wrapping in ``$...$``.

    Converts enum values like ``per_ms`` → ``\\mathrm{ms}^{-1}``, ``rad_per_ms`` → ``\\mathrm{rad}\\,\\mathrm{ms}^{-1}``.
    Returns an empty string for dimensionless / unknown units.
    """
    if unit is None:
        return ""
    key = unit.value if hasattr(unit, "value") else str(unit).strip()
    return _UNIT_TO_LATEX.get(key, r"\mathrm{" + key + r"}")


# Compound underscore forms in conventional notation, SymPy-parseable so they render anywhere.
_DISPLAY_SYMBOLS = {
    "per_s": "1/s",
    "per_ms": "1/ms",
    "per_mV": "1/mV",
    "mV_per_ms": "mV/ms",
    "mV_per_s": "mV/s",
    "mV2_per_ms3": "mV^2/ms^3",
    "per_nC": "1/nC",
    "per_pC": "1/pC",
    "mol_per_m3": "mol/m^3",
    "mol_per_cm3": "mol/cm^3",
    "mmol_per_m3": "mmol/m^3",
    "mol_per_m_per_A_per_s": "mol/m/A/s",
    "um3": "um^3",
    "m_per_s": "m/s",
    "mm_per_ms": "mm/ms",
    "Hz_per_nA": "Hz/nA",
    "S_per_m": "S/m",
    "H_per_m": "H/m",
    "uA_per_cm2": "uA/cm^2",
    "uF_per_cm2": "uF/cm^2",
    "S_per_cm2": "S/cm^2",
    "mS_per_cm2": "mS/cm^2",
    "S_per_m2": "S/m^2",
    "nS_per_mV": "nS/mV",
    "ohm": "ohm",
    "Mohm": "Mohm",
    "kohm_cm": "kohm cm",
    "degC": "degC",
    "rad_per_ms": "rad/ms",
    "rad_per_s": "rad/s",
    "kg_per_s": "kg/s",
    "m_per_s2": "m/s²",
    "N_per_m": "N/m",
    "s2": "s²",
    "per_unit": "p.u.",
    "dimensionless": "",
    "percent": "%",
    "arbitrary_unit": "a.u.",
}


def unit_to_ucum(unit):
    """The UCUM code of a curated unit, as its vendored record states it (``1`` for ``dimensionless``, ``[arb'U]`` for ``arbitrary_unit``), or ``None`` when the unit is uncurated.

    >>> unit_to_ucum("ms")
    'ms'
    >>> unit_to_ucum("year")
    'a'
    >>> unit_to_ucum("uA_per_cm2")
    'uA.cm-2'
    """
    facts = unit_facts(unit)
    return facts["ucum_code"] if facts else None


@cache
def unit_from_ucum(code):
    """The curated unit a UCUM *code* names: the one curated unit whose vendored QUDT record states that code, in either UCUM spelling of a division (``uA.cm-2`` or ``uA/cm2``), else what :func:`normalize_unit` reads it as, else ``None``.

    >>> unit_from_ucum("a")
    'year'
    >>> unit_from_ucum("/mV")
    'per_mV'
    >>> unit_from_ucum("mV/ms")
    'mV_per_ms'
    """
    owners = _by_ucum().get(code) or _by_ucum().get(_ucum_exponent_form(code), ())
    return owners[0] if len(owners) == 1 else normalize_unit(code)


def _ucum_exponent_form(code):
    """A UCUM *code* with each divisor after a ``/`` written as a negative exponent (``uA/cm2`` is ``uA.cm-2``), the spelling the vendored records use; a code with a divisor that is not one unit symbol is returned as given."""
    head, *divisors = str(code).split("/")
    terms = [head] if head else []
    for divisor in divisors:
        symbol = divisor.rstrip("0123456789")
        if not symbol.isalpha():
            return code
        terms.append(f"{symbol}-{divisor[len(symbol) :] or 1}")
    return ".".join(terms)


@lru_cache(maxsize=1)
def _by_ucum():
    """Curated units indexed by the UCUM code their QUDT record states."""
    index = {}
    for name, facts in vendored().items():
        if facts.get("curated") and facts.get("ucum_code"):
            index.setdefault(facts["ucum_code"], []).append(name)
    return index


def unit_to_symbol(unit):
    """Return the conventional display symbol for a UnitEnum value.

    For simple abbreviations (ms, mV, nA), the enum value IS the symbol.
    For compound forms (per_ms, mV_per_ms), returns conventional notation.

    >>> unit_to_symbol("ms")
    'ms'
    >>> unit_to_symbol("per_ms")
    '1/ms'
    >>> unit_to_symbol(None)
    ''
    """
    if unit is None:
        return ""
    # PermissibleValue (from getattr(UnitEnum, name)) has .text
    if hasattr(unit, "text"):
        key = unit.text
    else:
        key = str(unit)
    return _DISPLAY_SYMBOLS.get(key, key)
