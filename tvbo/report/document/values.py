"""A value, a unit, a range or a flag of a record as a cell of a table."""

import math
import re
from functools import cache

from tvbo.specify.elaboration.shapes import shape_terms
from tvbo.specify.records import as_list, keyed_items, slot_of
from tvbo.specify.sources.references import reference_source

_GREEK = {
    ord(letter): rf"$\{name}$"
    for names, letters in (
        ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau", "αβγδεζηθικλμνξπρστ"),
        ("upsilon phi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega", "υφχψωΓΔΘΛΞΠΣΦΨΩ"),
    )
    for name, letter in zip(names.split(), letters, strict=True)
}


def present(value):
    """True when a value carries information (not ``None`` / empty / ``''``)."""
    return value not in (None, "", [], {})


@cache
def symbol_latex(text):
    r"""Render ``text`` as an inline-LaTeX symbol via the reports' printer, memoised per name.

    sympy is a heavy import deliberately kept out of this module's import path (as are the other local imports here), so it is imported on first use; a report renders the same few names in every table, so each is rendered once.

    sympy renders a symbol *name* verbatim, so a LaTeX-active character in the source notation (``% # & $``) survives unescaped and would corrupt the enclosing ``$...$`` cell — ``%`` silently comments out the rest of the line, ``$`` closes math mode. sympy never emits these for a symbol, so they are escaped after rendering: a no-op for ordinary notation (Greek, sub/superscripts, ``\\`` commands), whose ``\\ { } _ ^`` sympy emits legitimately and must keep.
    """
    from sympy import Symbol

    from tvbo.specify.equations.latex_printer import EquationPrinter

    return re.sub(r"(?<!\\)([%#&$])", r"\\\1", EquationPrinter().doprint(Symbol(text)))


def display_symbol(obj, name):
    """Inline-LaTeX symbol for a report row, preferring an explicit ``symbol`` override.

    When a parameter / variable carries a ``symbol`` slot (e.g. ``w_+`` for an identifier ``w_plus``, or ``S^{(E)}`` for ``S_e``), render *that* symbol so the report matches the source's own notation; otherwise fall back to the element's name. Fully sympy-native — the override string is itself rendered via ``sympy.latex(Symbol(...))``, so it inherits Greek/subscript/superscript handling.
    """
    sym = slot_of(obj, "symbol", None)
    return symbol_latex(sym) if sym else symbol_latex(name)


LISTED = 8
"""How many values a report cell lists before it says how many there are."""


def told_by_span(value) -> bool:
    """Whether a report cell tells *value* by its count and span: it is a list of more than :data:`LISTED` numbers."""
    return (
        isinstance(value, (list, tuple))
        and len(value) > LISTED
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
    )


def format_number(value, decimals=4):
    """APA-style numeric formatting for report-table cells.

    Rounds to ``decimals`` decimal places, or to as many as a small number needs for three significant digits, and strips trailing zeros, so raw floats render publication-clean — ``0.8333333333`` → ``0.8333``, ``314.1592653589793`` → ``314.1593``, ``0.00256`` → ``0.00256``, ``40000.0`` → ``40000``, ``0.0`` → ``0`` — while very large or very small magnitudes fall back to scientific notation (``1e-06``). A list of more than ``LISTED`` numbers is told by their count and span, since a cell holding all of them runs over pages. Other values (strings, symbolic expressions, shorter lists) and booleans pass through unchanged.
    """
    if isinstance(value, bool):
        return value
    if told_by_span(value):
        finite = [v for v in value if math.isfinite(v)]
        span = f"{format_number(min(finite), decimals)} to {format_number(max(finite), decimals)}" if finite else "none finite"
        missing = f", {len(value) - len(finite)} not finite" if finite and len(finite) < len(value) else ""
        return f"{len(value)} values, {span}{missing}"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return value
    if x != x or x in (float("inf"), float("-inf")):  # nan / inf
        return value
    if x == 0:
        return "0"
    if abs(x) >= 1e6 or abs(x) < 10.0 ** (-decimals):
        mant, _, exp = f"{x:.{decimals}e}".partition("e")
        return f"{mant.rstrip('0').rstrip('.')}e{int(exp):+d}"
    places = max(decimals, 2 - math.floor(math.log10(abs(x))))
    return f"{x:.{places}f}".rstrip("0").rstrip(".")


def name_items(collection):
    """``(name, obj)`` pairs from a keyed collection in any shape :func:`tvbo.specify.records.keyed_items` reads, ``[]`` for ``None`` or empty; a list member without a ``name`` is keyed ``item_<i>``."""
    if not collection:
        return []
    return [(f"item_{i}" if key is None else key, obj) for i, (key, obj) in enumerate(keyed_items(collection))]


def unit_text(unit):
    """Render a unit as inline LaTeX, or the empty marker when absent."""
    from tvbo.specify.units.spellings import unit_to_latex

    unit_ltx = unit_to_latex(unit) if unit else ""
    return "$" + unit_ltx + "$" if unit_ltx else ""


def range_text(range_obj):
    """One-line summary of an explored range / domain (the labels of its values, ``[lo, hi]``, step, n), its numbers as declared, to eight decimals, since values close to a bifurcation differ in the fifth."""
    from tvbo.run.cells import axis_labels

    def number(value):
        return format_number(value, decimals=8)

    if not range_obj:
        return ""
    values = [str(number(v)) for v in axis_labels(range_obj)]
    if values:
        return "{" + ", ".join(values[:LISTED]) + ("..." if len(values) > LISTED else "") + "}"
    lo, hi = slot_of(range_obj, "lo"), slot_of(range_obj, "hi")
    step, n_points = slot_of(range_obj, "step"), slot_of(range_obj, "n")
    parts = []
    if lo is not None or hi is not None:
        parts.append(f"[{number(lo) if lo is not None else '-inf'}, {number(hi) if hi is not None else 'inf'}]")
    if step is not None:
        parts.append(f"step={number(step)}")
    if n_points is not None:
        parts.append(f"n={n_points}")
    if slot_of(range_obj, "log_scale", False):
        parts.append("log")
    return ", ".join(parts)


def distribution_text(distribution):
    """One-line summary of a sampling distribution (name, domain, parameters, axis, seed)."""
    if not distribution:
        return ""
    parts = [str(slot_of(distribution, "name", "Distribution"))]
    domain = range_text(slot_of(distribution, "domain"))
    if domain:
        parts.append(domain)
    parts += [
        f"{name}={format_number(slot_of(p, 'value'))}" for name, p in name_items(slot_of(distribution, "parameters", None))
    ]
    axis, seed = slot_of(distribution, "axis"), slot_of(distribution, "seed")
    if axis:
        parts.append(f"along {axis}")
    if seed is not None:
        parts.append(f"seed={seed}")
    return " ".join(parts)


def metadata_text(obj):
    """Domain / sampling cell: bounds + enforcement + distribution."""
    from tvbo.specify.elaboration.values import domain_enforcement

    bits = []
    dom = slot_of(obj, "domain")
    if present(dom):
        bits.append(range_text(dom))
        enf = domain_enforcement(dom)  # none / clamp / wrap (boundaries folded into domain)
        if enf != "none":
            bits.append(f"enforce={enf}")
    if present(slot_of(obj, "distribution")):
        bits.append(distribution_text(slot_of(obj, "distribution")))
    return "; ".join(bit for bit in bits if bit) or ""


def flag_text(obj, flags=None):
    """Flags cell: boolean flags + shape / dataset / reported optimum.

    ``flags`` is a list of ``(attr, label)`` pairs; it defaults to the standard parameter flags (``free``, ``heterogeneous``). A purely symbolic shape such as ``(n_nodes,)`` is skipped: it names the broadcast dimension rather than a concrete size, so it carries no information for a reader and would otherwise keep an empty Flags column alive. A concrete shape like ``(84, 84)`` is kept.
    """
    flags = PARAM_FLAGS if flags is None else flags
    labels = [label for name, label in flags if slot_of(obj, name, False)]
    for attr, key in (("shape", "shape"), ("source", "data"), ("reported_optimum", "optimum")):
        val = slot_of(obj, attr)
        if val is None or val == "":
            continue
        if attr == "shape" and not any(isinstance(term, int) for term in shape_terms(val) or ()):
            continue
        if attr == "source" and not isinstance(val, str):
            # `source` may be a structured object (iri / path / producer); show a concise pointer, never its raw repr.
            val = getattr(val, "iri", None) or getattr(val, "path", None) or getattr(val, "name", None) or type(val).__name__
        labels.append(f"{key}={val}")
    return ", ".join(labels) or ""


STATE_VAR_FLAGS = [("coupling_variable", "coupling"), ("stimulation_variable", "stimulation"), ("record", "recorded")]


PARAM_FLAGS = [("heterogeneous", "heterogeneous")]


_NUMBER_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")


def spelled(n: int) -> str:
    """A small computed count as a word, so a sentence can open with it. Anything past twelve stays a numeral."""
    n = int(n)
    return _NUMBER_WORDS[n] if 0 <= n < len(_NUMBER_WORDS) else str(n)


def plural(n, noun, words=False):
    """``1 state variable`` / ``2 state variables`` — a count with its noun agreed, with *words* a small count as a word."""
    return f"{spelled(n) if words else n} {noun}" + ("" if n == 1 else "s")


def derived_unit_text(derived, name):
    """A propagation-derived unit in parentheses, or nothing.

    Parenthesised because it is not a claim the model makes: additive homogeneity forces it from the quantities beside it. Printing it bare would put a unit nobody wrote into the published record.
    """
    latex = (derived or {}).get(str(name))
    return f"(${latex}$)" if latex else ""


def unit_latex(unit):
    """A propagated unit expression as inline LaTeX, named where it has a name.

    Propagation yields `kilogram*meter**2/(1000*ampere*second**3)`; that is `mV`, and reads far better said that way. Only where no curated unit matches does the base-unit product itself get typeset. Upright roman either way — a unit is not a variable, and italic `mV` reads as `m` times `V`.
    """
    from sympy import latex

    from tvbo.specify.units import unit_named
    from tvbo.specify.units.spellings import unit_to_latex

    if unit is None:
        return ""
    named = unit_named(unit)
    return unit_to_latex(named) if named else latex(unit)


def scalar(value):
    """A value keyed as a number where it is one, so ``6`` and ``6.0`` are one setting.

    Compared as text they are two, and the report then invents a difference that does not exist: Jansen1995's coupling writes ``v0: 6.0`` where its model writes ``6``, and the glossary listed $v_0$ twice — once as the model's, once as a symbol the coupling supposedly introduces. The conversion is exact, never rounded, so a genuine difference in the last decimal still reads as one.
    """
    try:
        return repr(float(value))
    except (TypeError, ValueError):
        return str(value)


def initial_text(sv):
    """A state variable's starting value: its distribution, else the value it starts at.

    An undeclared ``initial_value`` still starts somewhere — ``tvbo.specify.elaboration.values.initial_value`` supplies the fallback the run actually uses — so the report prints what is integrated rather than leaving the cell blank. Today's report drops the column entirely whenever no model declares one, which hides the starting state from every reader.
    """
    from tvbo.specify.elaboration.values import initial_value

    if present(slot_of(sv, "distribution")):
        return distribution_text(slot_of(sv, "distribution"))
    return str(format_number(initial_value(sv)))


def source_name(used):
    """What a reader knows the source of a stored value by: its experiment's number, its cohort's or analysis' name, or its IRI."""
    source, name = reference_source(used) or ("", "another run")
    return {"experiment": f"Experiment {name}", "analysis": f"the analysis `{name}`", "cohort": f"the cohort {name}"}.get(
        source, str(name)
    )


def sourced_text(p):
    """Where a parameter read from another run's result takes its value, or '' for one the recipe sets itself.

    A sourced parameter's declared `value` is a placeholder the run replaces, so printing it would state a number that never ran.
    """
    used = slot_of(p, "used")
    return f"from {source_name(used)}" if present(used) else ""


def value_text(p, swept=None):
    """A parameter's setting: its swept range where a sweep replaces it, where it is read from if another run supplies it, else its value."""
    if swept:
        return swept
    if sourced_text(p):
        return sourced_text(p)
    value = format_number(slot_of(p, "value", ""))
    dist = distribution_text(slot_of(p, "distribution")) if present(slot_of(p, "distribution")) else ""
    if dist and value in ("", None):
        return dist
    return f"{value} ({dist})" if dist else str(value)


def meaning(obj, name=""):
    """The glossary cell for a symbol: what the recipe says it means, or nothing.

    Deliberately does *not* fall back to the symbol's own name — printing "y0" as the meaning of $y_0$ fills the cell without informing anyone, and hides from the author that the description is missing.
    """
    return str(slot_of(obj, "description", "") or slot_of(obj, "definition", "") or slot_of(obj, "label", "") or "")


def time_text(value, unit=None, decimals=4):
    """A time with the integrator's own unit, never an assumed one.

    A time of a second or more declared in milliseconds is given in seconds.
    """
    if value in (None, ""):
        return ""
    if unit == "ms" and isinstance(value, (int, float)) and abs(value) >= 1000:
        value, unit = value / 1000, "s"
    return f"{format_number(value, decimals)} {unit or 's'}".strip()


def speed_text(conduction_speed):
    """A conduction speed with its own unit, or "none" where the network has no delays.

    A speed is not a time: routing it through :func:`time_text` prints "3 mm_per_ms" or, where the unit is undeclared, the seconds default applied to a velocity.
    """
    from tvbo.specify.units.spellings import unit_to_symbol

    value = slot_of(conduction_speed, "value", None)
    if not value:
        return "none"
    return f"{format_number(value)} {unit_to_symbol(slot_of(conduction_speed, 'unit', None) or 'mm/ms')}"


def reference_text(experiment):
    """The paper figure(s) an experiment targets, from its declared references."""
    refs = as_list(slot_of(experiment, "references", None) or None)
    out = [str(slot_of(r, "label", None) or slot_of(r, "name", None) or r).strip() for r in refs]
    return ", ".join(r for r in out if r)


def id_text(ids):
    """Experiment ids in numeric order, comma-separated.

    Ordering them as text gives ``1, 2, 20, 21, 3, 30`` — Deco2014 records the same three observables across ten experiments and listed them in exactly that order.
    """

    def key(i):
        s = str(i)
        return (0, int(s), "") if s.lstrip("-").isdigit() else (1, 0, s)

    return ", ".join(sorted((str(i) for i in ids), key=key))


def slug(text):
    """A stable cross-reference slug: lowercase, non-alphanumerics collapsed to hyphens."""
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", str(text).lower())).strip("-") or "x"


def greek_latex(text: str) -> str:
    """*text* with every Greek letter outside a formula as LaTeX, for text quoted from a source: the typefaces of a printed report have no Greek."""
    parts = str(text).split("$")
    return "$".join(part if i % 2 else part.translate(_GREEK) for i, part in enumerate(parts))


def capital(text: str) -> str:
    """*text* with a capital first letter, unless it starts with a symbol such as ``a_d``, and its Greek letters as formulas."""
    text = greek_latex(text)
    return text if set(text.partition(" ")[0]) & set("_^") else text[:1].upper() + text[1:]


def sentence(text) -> str:
    """*text* as a sentence, with a capital first letter and a stop."""
    text = str(text or "").strip()
    if not text:
        return ""
    return capital(text) if text[-1] in ".!?" else capital(text) + "."


def clause(title: str) -> str:
    """A *title* as it stands inside a sentence; a first word with a capital or a digit after its first letter (EEG, N1) and an abbreviated one (Fig.) keep their capital."""
    first = title.split(" ", 1)[0]
    return title if first.endswith(".") or not (first[1:].islower() or first == "A") else title[:1].lower() + title[1:]


def listed(items) -> str:
    """*items* as an English list: ``a``, ``a and b``, ``a, b and c``."""
    items = [str(i) for i in items]
    return " and ".join(filter(None, [", ".join(items[:-1]), *items[-1:]]))


def quantity_text(p) -> str:
    """The value of a parameter with its unit, or where another run gives it."""
    return sourced_text(p) or " ".join(filter(None, [value_text(p), unit_text(slot_of(p, "unit"))]))


def setting_text(p, name) -> str:
    """A parameter as a sentence sets it: its symbol, its value and its unit, or where another run gives it."""
    return f"${display_symbol(p, name)}$ {'' if sourced_text(p) else '= '}{quantity_text(p)}"
