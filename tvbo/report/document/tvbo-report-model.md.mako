<%doc>
Model / Dynamics Report Template
================================

Embeddable methods-style block describing a Dynamics (neural mass) model.
No '#' headings: section labels use bold so the rendered block can be
copied into a manuscript chapter, slide deck or larger report without
breaking the host document's heading hierarchy.

Order (mirrors a typical "Model" methods sub-section):
  1. Title (bold) + description
  2. State Equations
  3. Derived Variables (the "where ..." block)
  4. Functions (helpers used in the equations)
  5. State Variables (initial conditions table)
  6. Parameters table
  7. Derived Parameters (auxiliary expressions)
  8. References
</%doc>
<%
import re
from sympy import Symbol
from tvbo.specify.equations.latex import latex
from tvbo.explore.bibliography import get_citation
from tvbo.report import document as report
from tvbo.specify.records import slot_of

derivative_notation = context.get('derivative_notation', 'd')
mul_symbol = context.get('mul_symbol', None)
reorder = context.get('reorder', False)

# Display overrides passed to every `latex` call, so equations use the source's own notation (``w_plus`` as ``w_+``).
symbol_names = {}

def latex_equation(eq):
    return report.equation_latex(eq, derivative_notation, symbol_names, mul_symbol, reorder)

if 'experiment' in context.keys():
    model = context.get('experiment').dynamics
else:
    model = context.get('dynamics', context.get('model'))

# Resolution lives on the model in Dynamics.symbol_map; the template only consumes it.
symbol_names.update(model.symbol_map())

# A passed `baseline` renders only what this model adds or changes, report.model_delta doing the comparison.
_baseline = context.get('baseline', None)
_delta = report.model_delta(model, _baseline) if _baseline is not None else None

_equations = report.model_equation_groups(model, delta=_delta, reorder=reorder)
state_equations = _equations['state']
derived_variables = _equations['derived']
derived_parameters = _equations['derived_parameters']
functions = _equations['functions']

outputs = list(model.output or [])

# Rendered from the model's own event declarations, so the report is complete for a spiking model too; parsed in the model's scope, so a state variable named E or I reads as the author's symbol.
_scope = report.symbol_scope(model)
events_lines = []
for _en, _ev in (getattr(model, 'events', None) or {}).items():
    _cond = slot_of(slot_of(_ev, 'condition', None), 'rhs', None)
    _aff = slot_of(slot_of(_ev, 'affect', None), 'rhs', None)
    _parts = []
    if report.present(_cond):
        try:
            _c = latex(_scope.parse(str(_cond)), symbol_names=symbol_names)
        except Exception:
            _c = str(_cond)
        _parts.append(f"when ${_c}$")
    # An affect may hold several ';'-separated assignments, so render each with sympy rather than the joined string.
    _updates = []
    for _stmt in str(_aff or '').split(';'):
        _stmt = _stmt.strip()
        if not _stmt or '=' not in _stmt:
            continue
        _l, _r = _stmt.split('=', 1)
        try:
            _updates.append(f"{latex(Symbol(_l.strip()), symbol_names=symbol_names)} \\leftarrow "
                            f"{latex(_scope.parse(_r), symbol_names=symbol_names)}")
        except Exception:
            _updates.append(_stmt)
    if _updates:
        _parts.append("$" + ",\\; ".join(_updates) + "$")
    events_lines.append(f"- *{_en}*: " + ", ".join(_parts))

# coupling_inputs is the rendered surface, each input being its own term.
coupling_inputs = getattr(model, 'coupling_inputs', {}) or {}
if _delta is not None:
    coupling_inputs = {n: o for n, o in report.name_items(coupling_inputs) if n in _delta.coupling_inputs}
model_summary = []
if getattr(model, 'model_type', None):
    model_summary.append(f"type: {model.model_type}")
if getattr(model, 'system_type', None):
    model_summary.append(f"system: {model.system_type}")
if getattr(model, 'autonomous', None) is not None:
    model_summary.append(f"autonomous: {model.autonomous}")
if getattr(model, 'number_of_modes', None):
    model_summary.append(f"modes: {model.number_of_modes}")
model_summary.append(f"state variables: {len(model.state_variables)}")
model_summary.append(f"parameters: {len(model.parameters)}")
if model.derived_variables:
    model_summary.append(f"derived variables: {len(model.derived_variables)}")
if model.derived_parameters:
    model_summary.append(f"derived parameters: {len(model.derived_parameters)}")
if model.functions:
    model_summary.append(f"functions: {len(model.functions)}")
if events_lines:
    model_summary.append(f"events: {len(events_lines)}")
if outputs:
    model_summary.append("outputs: " + ", ".join(outputs))

# Resolve references
refs_src = None
if getattr(model, 'ontology', None) is not None:
    refs_src = getattr(model.ontology, 'has_reference', None)
if not refs_src:
    refs_src = getattr(model, 'has_reference', None)
ref_names = []
if refs_src:
    if isinstance(refs_src, str):
        refs_src = [refs_src]
    for r in refs_src:
        name = getattr(r, 'name', None) or (r if isinstance(r, str) else None)
        if name:
            ref_names.append(name)
    ref_names.sort()
if not ref_names:
    raw_refs = getattr(model, 'references', None) or []
    if isinstance(raw_refs, str):
        raw_refs = [raw_refs]
    ref_names = list(raw_refs)
# 'quarto' emits inline @key citations and no References list, the host document's bibliography resolving them.
citeformat = context.get('citeformat', None)
_quarto_cites = ("[" + "; ".join("@" + n for n in ref_names) + "]") if (citeformat == 'quarto' and ref_names) else ""
%>\
**${model.name}**${' ' + _quarto_cites if _quarto_cites else ''}

% if model.description:
${re.sub(r"(?<=\S)[ \t]*\n[ \t]*(?=\S)", " ", model.description)}

% endif
${'; '.join(model_summary)}.

% if _delta is not None:
Shown **relative to the base model** (${_delta.base_label}) — only new or changed state variables, parameters, derived variables and couplings are listed; everything else is inherited unchanged.

% endif
% if state_equations:
**State Equations**

${report.equation_block([latex_equation(eq) for eq in state_equations])}

% endif
% if derived_variables:
where

${report.equation_block([latex_equation(eq) for eq in derived_variables])}

% endif
% if functions:
with

${report.equation_block([latex_equation(eq) for eq in functions])}

% endif
<%
_svars_show = model.state_variables if _delta is None else {n: s for n, s in report.name_items(model.state_variables) if n in _delta.new_svars}
%>\
% if _svars_show:
**State Variables**

${report.state_variable_table(_svars_show)}

% endif
<%
_params_show = model.parameters if _delta is None else {n: p for n, p in report.name_items(model.parameters) if n in _delta.params}
%>\
% if _params_show:
**Parameters**

${report.parameter_table(_params_show)}

% endif
% if coupling_inputs:
<%
# One md_table rather than a hand-rolled one, so empty columns drop and a scalar-only list collapses to text.
ci_rows = [[nm, slot_of(o, "source", ""),
            ("" if slot_of(o, "dimension", "") in (1, "1", None, "") else slot_of(o, "dimension", "")),
            ", ".join(slot_of(o, "keys", []) or []), slot_of(o, "description", "") or ""]
           for nm, o in coupling_inputs.items()]
%>\
**Coupling Inputs**

${report.md_table(["Input", "Source", "Dimension", "Keys", "Description"], ci_rows, aligns=["l", "l", "r", "l", "l"])}

% endif
% if events_lines:
**Events**

${'\n'.join(events_lines)}

% endif
% if derived_parameters:
**Derived Parameters**

${report.equation_block([latex_equation(eq) for eq in derived_parameters])}

% endif
% if ref_names and citeformat != 'quarto':
**References**

${"\n".join(f"- {citation}" for citation in sorted(get_citation(n) for n in ref_names))}
% endif
