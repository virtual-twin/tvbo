"""A model's, a coupling's and an event's equations as a report prints them."""

import re
from pathlib import Path

from tvbo.report.document.values import format_number, name_items, slug, symbol_latex
from tvbo.specify.records import as_list, slot_of
from tvbo.specify.sources.yaml_loader import looks_like_path


def equation_latex(eq, derivative_notation="dot", symbol_names=None, mul_symbol=None, reorder=False):
    r"""One SymPy equation as LaTeX, with the derivative written the report's way and a float that holds a whole number written as that number.

    Takes an already-parsed ``Eq`` — never a source string. Re-parsing an authored right-hand side needs a symbol vocabulary assembled by hand, and every symbol the assembler forgets (an event's name, a coupling term) turns into a silent fall-back to raw Python in the middle of the Methods section. ``Dynamics.get_equations()`` has already done that resolution against the model's own scope, so this only prints.

    The terms stand in the order *eq* holds them, which is the recipe's for an equation parsed unevaluated (:func:`as_written`); *reorder* prints an evaluated one in SymPy's canonical order instead. Either way it is set by :data:`PRINTING`.

    Args:
        eq: A SymPy ``Eq`` or expression, parsed unevaluated unless *reorder*; a derivative left-hand side gets dot notation, over the state alone where the state is written as a function of time.
        derivative_notation: ``"dot"`` for ``\\dot{x}``, anything else for ``dx/dt``.
        symbol_names: ``{Symbol: latex}`` display overrides (``Dynamics.symbol_map()``).
        mul_symbol: Passed through to the printer.
        reorder: Print the terms in SymPy's canonical order rather than as written.
    """
    from sympy import Derivative, Eq, Float, Integer, Mul, Symbol, evaluate
    from sympy.core.function import AppliedUndef

    from tvbo.specify.equations.latex import latex

    settings = {**PRINTING, "order": None if reorder else "none", "mul_symbol": mul_symbol, "symbol_names": symbol_names or {}}
    with evaluate(reorder):
        # 2.0 prints as 2, as a paper writes it
        eq = eq.xreplace({number: Integer(int(number)) for number in eq.atoms(Float) if float(number).is_integer()})
    if not reorder:
        eq = as_written(eq)
    factors = {factor for product in eq.atoms(Mul) for factor in product.args if factor.is_Symbol} - set(symbol_names or {})
    if mul_symbol is None and any(latex(factor).startswith(r"\mathrm") for factor in factors):
        settings["mul_symbol"] = "dot"

    def printed(part):
        return latex(part, **settings)

    if derivative_notation == "dot" and isinstance(eq, Eq) and isinstance(eq.lhs, Derivative):
        deriv = eq.lhs
        state = Symbol(deriv.expr.func.__name__) if isinstance(deriv.expr, AppliedUndef) else deriv.expr
        lhs = derivative_latex(printed(state), time_order(deriv))
        return f"{lhs} = {printed(eq.rhs)}"
    return printed(eq)


PRINTING = {"long_frac_ratio": 2}
r"""How every equation is set, beside the order of its terms: a fraction whose numerator runs long splits after its leading factors, ``\frac{a}{N} \sum_j …`` and ``\frac{2 \pi}{1000} \left(…\right)``, where SymPy stands the whole product over the denominator."""


def as_written(expr):
    r"""*expr*, parsed unevaluated, in the form SymPy's printer sets as written: nested sums and products flattened in their order, and the numbers of a product folded into one leading coefficient, left out where it is one.

    SymPy prints an unevaluated product that holds a number past its first factor factor by factor, ``\left(…\right) 2 \pi \frac{1}{1000}``, and a coefficient of one as ``1 x``; the order of the terms of a sum, which is what the recipe's author chose, is kept. Every other node is kept as it stands, and rebuilt unevaluated where one of its arguments changed, since evaluating would turn ``\sin(\theta_j - \theta_i)`` into ``-\sin(\theta_i - \theta_j)``; a constructor that alters its arguments even then, as a ``Sum`` puts a factor of one before its summand, is bypassed.
    """
    from sympy import Basic, Mul, evaluate
    from sympy.concrete.expr_with_limits import ExprWithLimits

    args = [as_written(arg) for arg in expr.args]
    if expr.is_Add or expr.is_Mul:
        args = [term for arg in args for term in (arg.args if arg.func is expr.func else (arg,))]
    if expr.is_Mul:
        coefficient = Mul(*(arg for arg in args if arg.is_Number))
        args = [*([] if coefficient == 1 else [coefficient]), *(arg for arg in args if not arg.is_Number)]
        if len(args) < 2:
            return args[0] if args else coefficient
    if len(args) == len(expr.args) and all(new is old for new, old in zip(args, expr.args, strict=True)):
        return expr
    with evaluate(False):
        rebuilt = expr.func(*args)
    if rebuilt.args == tuple(args):
        return rebuilt
    kept = Basic.__new__(expr.func, *args)
    if isinstance(expr, ExprWithLimits):
        kept.is_commutative = expr.is_commutative  # its constructor sets it, and a product holding it reads it
    return kept


def time_order(derivative):
    r"""How many times *derivative* differentiates with respect to time.

    By name: ``Symbol("t")`` and ``Symbol("t", real=True)`` are different objects that print identically, so an identity test reads order 0 for a first derivative taken in a scope that carries assumptions — and prints ``\frac{d^0}{d t^0}``.
    """
    return sum(1 for variable in derivative.variables if str(variable) == "t")


def derivative_latex(base, order):
    r"""``base`` under ``order`` time derivatives, dotted where dots exist, the dot on the symbol and not on its subscript (``\dot{y}_{0}``, and ``\dot{\theta}_{i}`` for a state indexed by node, which prints ``{\theta}_{i}``)."""
    dots = {1: "dot", 2: "ddot", 3: "dddot"}.get(order)
    if not dots:
        return f"\\frac{{d^{order}}}{{d t^{order}}} {base}"
    symbol = re.fullmatch(r"\{?(\\?[A-Za-z]+|\\mathrm\{[A-Za-z]+\})\}?(_\{.*\}|_\w)?", base)
    return f"\\{dots}{{{symbol[1]}}}{symbol[2] or ''}" if symbol else f"\\{dots}{{{base}}}"


def equation_block(equations):
    """LaTeX equations (``lhs = rhs``) as one display block aligned at their equals signs, the form a group of model equations takes in a report."""
    lines = [equation.replace(" = ", " &= ", 1) for equation in equations]
    separator = " \\\\[0.6em]\n" if any("\\frac" in line for line in lines) else " \\\\\n"  # fractions need air between rows
    return "$$\n\\begin{aligned}\n" + separator.join(lines) + "\n\\end{aligned}\n$$"


EQUATION_GROUPS = {
    "state": "state-equations",
    "derived": "derived-variables",
    "derived_parameters": "derived-parameters",
    "functions": "functions",
    "output": "output-transformations",
}
"""Display group → the key :meth:`Dynamics.get_equations` files it under."""


def equation_name(eq):
    """The name an equation defines: ``x`` for ``Eq(Derivative(x, t), …)``, ``Sigm`` for ``Eq(Sigm(v), …)``."""
    from sympy import Derivative, Symbol

    lhs = eq.lhs.expr if isinstance(eq.lhs, Derivative) else eq.lhs
    return lhs.name if isinstance(lhs, Symbol) else type(lhs).__name__


def model_equation_groups(model, delta=None, reorder=False):
    """Every equation a model states, grouped for display and already parsed, as written unless *reorder* (:func:`equation_latex`).

    One call to :meth:`Dynamics.get_equations`, which resolves each equation against the model's own scope and folds conditional branches into a ``Piecewise``. A template that rebuilds any of these groups from ``equation.rhs`` instead re-parses without that scope — the mistake :func:`equation_latex` exists to prevent — and drops outright every equation written purely as branches, whose ``rhs`` is ``None``.

    Args:
        model: The `Dynamics` to read.
        delta: Optional `model_delta` result; state and derived variables are narrowed to the ones it reports as changed, so a derived model shows only its own additions.
        reorder: Parse them evaluated, for SymPy's canonical order, rather than as written.
    """
    groups = model.get_equations(format="dict", evaluate=reorder)
    equations = {name: list(groups.get(key, [])) for name, key in EQUATION_GROUPS.items()}
    if delta is not None:
        equations["state"] = [eq for eq in equations["state"] if equation_name(eq) in delta.eq_svars]
        equations["derived"] = [eq for eq in equations["derived"] if equation_name(eq) in delta.dvars]
    return equations


_EQUATION_MEMBERS = {
    "state": "state_variables",
    "derived": "derived_variables",
    "derived_parameters": "derived_parameters",
    "functions": "functions",
}
"""Kind of equation → the collection of the model whose members state it."""


def model_equations(model, kind="state", derivative_notation="dot", mul_symbol=None, reorder=False):
    """``(name, latex)`` for a model's equations of one kind, from its symbolic form, as written unless *reorder* (:func:`equation_latex`).

    ``kind`` selects ``state`` (state variables), ``derived`` (derived variables), ``derived_parameters`` or ``functions``, a function reading ``f(args) = rhs``. The equations come from :meth:`Dynamics.get_equations`, so the report shows the same expressions the backend integrates. The *name* comes back with the LaTeX because a numbered report has to anchor each equation on the variable it defines, and because a variant prints only the subset its delta names.
    """
    members = getattr(model, _EQUATION_MEMBERS[kind], None) or {}
    symbol_names = model.symbol_map() if hasattr(model, "symbol_map") else {}
    return [
        (name, equation_latex(eq, derivative_notation, symbol_names, mul_symbol, reorder))
        for name, eq in equations_of(model, evaluate=reorder).items()
        if name in members
    ]


def model_equations_latex(model, kind="state", derivative_notation="dot", mul_symbol=None, reorder=False):
    """A model's equations of one kind, each as LaTeX (names dropped)."""
    return [ltx for _, ltx in model_equations(model, kind, derivative_notation, mul_symbol, reorder)]


def coupling_key(cpl) -> str:
    """What makes two experiments' couplings one coupling of the report: its name, else its label."""
    return str(slot_of(cpl, "name", None) or slot_of(cpl, "label", None) or id(cpl))


def coupling_of(experiments):
    """The distinct couplings these experiments use, in declared order."""
    seen, out = set(), []
    for exp in experiments:
        for cpl in as_list(slot_of(exp, "coupling", None) or slot_of(slot_of(exp, "network"), "coupling", None)):
            key = coupling_key(cpl)
            if key not in seen:
                seen.add(key)
                out.append(cpl)
    return out


def network_equations_latex(experiment, reorder=False) -> list[str]:
    r"""The equations of *experiment* as a network of its nodes, each as LaTeX, one line per state variable as a paper prints its network model, as written unless *reorder* (:func:`equation_latex`).

    The model's state equations and derived variables are written at a receiving node with each coupling substituted for the input it feeds (:meth:`SimulationExperiment.couplings_by_input`), every quantity that varies over the nodes indexed by node and every state read at its time where a coupling is delayed (:meth:`SimulationExperiment.symbolic`); the model's functions follow. A symbol the model declares for display (``Dynamics.symbol_map()``) prints as it does in the report's own equations. A model no coupling feeds is a single node, and prints its own equations.
    """
    model = experiment.dynamics
    functions = model_equations_latex(model, "functions", reorder=reorder)
    feeds = experiment.couplings_by_input()
    names = model.symbol_map()
    if not feeds:
        state, derived = (model_equations_latex(model, kind, reorder=reorder) for kind in ("state", "derived"))
        return [*state, *derived, *functions]
    delays = any(slot_of(c, "delayed", False) for c in feeds.values())
    system = experiment.symbolic(integrate=True, indexed=True, delays=delays, evaluate=reorder)
    equations = (_named_at_node(eq, names) for eq in (*system["state"], *system["derived"]))
    return [*(equation_latex(eq, symbol_names=shown, reorder=reorder) for eq, shown in equations), *functions]


def _named_at_node(eq, names) -> tuple:
    """*eq*, an equation of a network whose states are functions of time (``theta_i(t)``), with the display overrides *names* (``Dynamics.symbol_map()``) reaching them: each state one names is a symbol standing for it, returned in the overrides beside the equation, since SymPy prints a function by its own name."""
    from sympy import Symbol, evaluate
    from sympy.core.function import AppliedUndef

    from tvbo.specify.equations.latex import latex

    shown, stand_in = dict(names), {}
    for read in eq.atoms(AppliedUndef):
        state, _, node = read.func.__name__.rpartition("_")
        if Symbol(state) in names:
            stand_in[read] = Symbol(str(read))
            shown[stand_in[read]] = (
                rf"{{{names[Symbol(state)]}}}_{{{node}}}{{\left({latex(read.args[0], **PRINTING)} \right)}}"
            )
    with evaluate(False):
        return eq.xreplace(stand_in), shown


def coupling_latex(coupling, inputs=(), reorder=False) -> str:
    r"""The assembled equation of *coupling* as the report prints it: ``c_{glob} = …``, named by the model *inputs* it feeds (:meth:`SimulationExperiment.couplings_by_input`), its right-hand side alone when it feeds none, or empty when it cannot be assembled.

    The symbolic form (:meth:`Coupling.symbolic`) reads every state at its time where the coupling declares ``delayed``, so a delayed coupling does not read as its instantaneous twin, and is printed as written unless *reorder* (:func:`equation_latex`), as a network's equation (:func:`network_equations_latex`) prints the coupling it substitutes; a coupling it cannot build falls back to :attr:`Coupling.equation`, and one neither can build prints no equation.
    """
    from sympy import Symbol

    from tvbo.specify.equations.latex import latex

    try:
        assembled = coupling.symbolic(delays=bool(getattr(coupling, "delayed", False)))
        rhs = "" if assembled is None else equation_latex(assembled, reorder=reorder)
    except Exception:
        try:
            assembled = coupling.equation
            rhs = "" if assembled is None else latex(assembled)
        except Exception:
            rhs = ""
    return " = ".join([*(latex(Symbol(name)) for name in inputs), rhs]) if rhs else ""


def symbol_scope(model=None):
    """The parser namespace for *model*'s expressions: its own symbol table over the builtin shadow, or the shadow alone when there is no model to ask.

    A report typesets text the model wrote, and a parse without the model's names reads ``E`` as Euler's number and ``I`` as the imaginary unit. The event and symbol tables parse through a scope from here; `model_functions` declares its vocabulary to `parse_eq` directly.
    """
    from tvbo.specify.equations.symbols import BUILTIN_SHADOW

    system = getattr(model, "symbolic_system", None)
    return BUILTIN_SHADOW if system is None else BUILTIN_SHADOW.extend(system.scope())


def parse(text, scope=None, evaluate=True):
    """*text* parsed in *scope* — any mapping of names, the builtin shadow when none is given — evaluated or as written. `parse_eq` copies the mapping before SymPy writes into it, so a caller's scope is never mutated."""
    from tvbo.specify.equations.expression import parse_eq
    from tvbo.specify.equations.symbols import BUILTIN_SHADOW

    return parse_eq(str(text), local_dict=BUILTIN_SHADOW if scope is None else scope, evaluate=evaluate)


def targets(event) -> str:
    """Where an event lands: the nodes it names, with the weight each receives when it states weights."""
    nodes = slot_of(event, "nodes", None)
    if not nodes:
        return ""
    weights = slot_of(event, "weights", None)
    named = f"nodes {', '.join(map(str, nodes))}"
    return f"{named} with weights {', '.join(format_number(w) for w in weights)}" if weights else named


def event_equations(events, stimuli, derivative_notation="dot", scope=None, reorder=False) -> str:
    """The events named in *stimuli* as display equations, one ``name(t) = ...`` per event, as written unless *reorder* (:func:`equation_latex`).

    *stimuli* are the stimulus waveforms the run's container holds (`tvbo.run.results.stimuli.stimulus_waveforms`), so the report states a drive exactly when the container records it. A stimulus is a function of time added to the port it is named after; written as a display equation it reads like the state equations beside it, where the row of `event_table` can only hold it inline.
    """
    by_name = dict(name_items(events))
    return "\n".join(
        f"$${name}(t) = {equation_latex(parse(slot_of(by_name[name], 'equation').rhs, scope, reorder), derivative_notation, reorder=reorder)}$$"
        for name in stimuli
    )


def equations_of(model, evaluate=True):
    """A model's symbolic equations, however it was built, evaluated or as written (:meth:`Dynamics.get_equations`).

    Every ``Dynamics`` answers ``get_equations`` — the generated class carries it from ``DynamicsMethods`` — so a per-node model on a heterogeneous network is read where it stands, against the same parse the backend integrates. Treating it as "no equations" printed a Methods section with **no mathematics at all** for every heterogeneous study: Mongillo2008's twenty-nine experiments got symbol tables and nothing else, and Deco2014 lost both of its spiking families.

    The promotion below is for something that is not a ``Dynamics`` at all: the authored right-hand sides must not be re-parsed here against a hand-assembled vocabulary (see :func:`equation_latex`), so ``Dynamics.from_datamodel`` gives back the same resolution instead. A model that still cannot resolve is a legitimate miss, not a crash.
    """
    if hasattr(model, "get_equations"):
        return model.get_equations(evaluate=evaluate) or {}
    try:
        from tvbo.specify.datamodel import Dynamics

        return Dynamics.from_datamodel(model).get_equations(evaluate=evaluate) or {}
    except Exception:
        return {}


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def source_text(names):
    """An observation's sources: symbols as math, anything else as literal code.

    A source is usually a state variable, but it can equally be a pointer into external data — ``phenotype:Schirner2023_HCPYA_phenotype#PMAT24_A_RTCR``, or a dotted path like ``network.observations.BoldCorrelation``. Typesetting those as math asks the engine to parse ``#`` and ``:`` as operators; pandoc rejected the first outright ("unexpected '#'") and passed it through as raw TeX, and the second rendered as a product of variables named after its path segments.
    """
    if not names:
        return ""
    return ", ".join(f"${symbol_latex(n)}$" if _IDENTIFIER.fullmatch(n) else f"`{n}`" for n in names)


def section_slug(text):
    """An ASCII anchor for a generated heading, so no renderer has to derive one.

    Left to itself Quarto builds a heading's identifier from the heading *text*, which here is recipe-authored and may hold anything: Cortes2013 labels an experiment with ``I₀``, and the derived Typst label ``<…-in-i₀-…>`` failed the compile outright with "unclosed label". Emitting our own slug keeps the identifier alphanumeric whatever the label says, and makes it stable — it no longer changes when someone edits the wording.
    """
    return slug(text)


class Equations:
    r"""Numbering and cross-reference labels for one rendered report.

    A report that prints ``$$...$$`` and nothing else cannot be referred to: Jansen1995 numbers 19 equations and its prose says "Eq. 3" and "Eqs. 15-17", and our render had no way to point at any of them. This assigns each equation a display number and, where the target format supports one, an anchor.

    ``style`` is the caller's choice, per the ``equations=`` argument:

    - ``semantic`` — anchor from the model and the variable (``#eq-jansenrit-y3``), so a reference survives an experiment being added or reordered ahead of it.
    - ``sequential`` — anchor is the number (``#eq-4``); reads naturally in raw markdown but silently repoints every reference when an equation is inserted before it.
    - ``none`` — no numbering at all.

    ``format`` picks the syntax: ``qmd`` emits Quarto's ``{#eq-...}``, everything else emits ``\\tag{n}`` inside the math, which MathJax and pandoc-to-LaTeX both honour.
    """

    def __init__(self, style="semantic", format="markdown", prefix=""):
        self.style, self.format, self.prefix = style, format, prefix
        self.n = 0
        self.anchors = {}
        self._used = set()

    def heading_anchor(self, anchor):
        """The `` {#anchor}`` a heading carries in Quarto, unique in this report; other formats have no heading attributes, so nothing."""
        return f" {{#{self.unique_anchor(anchor)}}}" if self.format == "qmd" else ""

    def unique_anchor(self, anchor):
        """*anchor*, suffixed if this report already used it.

        A variant may share its base model's name — Pang2023's haemodynamic wave model is declared under the same name as the wave model it extends — and both redefine the same state variable. Emitting the anchor twice makes every reference to it ambiguous, and Quarto resolves the duplicate silently. Tables register here too, so one report has one namespace: Mongillo2008 declares four distinct ``Ext_E`` input models and would otherwise emit ``#tbl-delta-ext-e`` four times.
        """
        candidate, n = anchor, 2
        while candidate in self._used:
            candidate, n = f"{anchor}-{n}", n + 1
        self._used.add(candidate)
        return candidate

    def block(self, expression, model=None, key=None):
        """Render one display equation, numbered and anchored per this report's style."""
        if self.style == "none":
            return f"$${expression}$$"
        self.n += 1
        if self.style == "sequential":
            anchor = f"eq-{self.prefix}{self.n}" if self.prefix else f"eq-{self.n}"
        else:
            stem = slug(slot_of(model, "name", None) or slot_of(model, "label", None) or "model")
            anchor = f"eq-{self.prefix}{stem}-{slug(key or self.n)}"
        anchor = self.unique_anchor(anchor)
        if key is not None and model is not None:
            self.anchors[(id(model), str(key))] = (anchor, self.n)
        if self.format == "qmd":
            return f"$${expression}$$ {{#{anchor}}}"
        return f"$${expression} \\tag{{{self.n}}}$$"

    def ref(self, model, key):
        """A cross-reference to an equation already rendered, or "" if it was not."""
        anchor, number = self.anchors.get((id(model), str(key)), ("", 0))
        if not anchor:
            return ""
        return f"@{anchor}" if self.format == "qmd" else f"Eq. ({number})"


_PYTHON_CELL = re.compile(r"```+\s*\{python\}.*?```+", re.S)


_DISPLAY_MATH = re.compile(r"\$\$(.+?)\$\$", re.S)


def unrendered_equations(source):
    """Display equations written by hand in a report body, as ``(line, equation)``.

    An equation belongs in a report only if the code runs it, and it gets there by being rendered from the recipe — never typed. A typed one can drift from what executes, and the reader has no way to tell which they are looking at. Pang2023 carried the paper's PDE, hand-set, above a section explaining that TVBO does not integrate that PDE.

    Executable cells are stripped first, so equations that :meth:`SimulationStudy.report` emits are not flagged: the check is for ``$$…$$`` typed into the prose.

    Assert this is empty in the report's own harness cell, so a hand-written equation fails the render rather than reaching a reader::

        bad = report.unrendered_equations("report.qmd")
        assert not bad, f"hand-written equations: {bad}"

    Args:
        source: Path to a ``.qmd``/``.md`` file, or its text.

    Returns:
        ``(line number, equation source)`` for each hand-written display equation, in document order. Empty when the report renders all of its mathematics.
    """
    text = Path(source).read_text(encoding="utf-8") if looks_like_path(source) else str(source)
    prose = _PYTHON_CELL.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    return [(prose[: m.start()].count("\n") + 1, " ".join(m.group(1).split())) for m in _DISPLAY_MATH.finditer(prose)]
