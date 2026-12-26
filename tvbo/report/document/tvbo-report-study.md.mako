<%doc>
Study Methods Report
====================

One Methods section for a whole study, not one per experiment. Experiments that share a
model share its equations and its symbol table; a model that only varies its sibling
contributes its delta alone. What every experiment holds in common is stated once, and
the table compares only what actually differs.

Context Variables:
- experiments: the SimulationExperiment list to describe, in declared order
- part: 'main' | 'supplementary' | 'all' — which experiments carry their full paragraph and a row in the tables; 'supplementary' renders in full only the models no main experiment uses and refers to the main section for the others, so the two parts share no anchor
- level: heading depth the block is inserted at, so it nests under its host section
- fmt: 'qmd' (Quarto anchors) or 'markdown' (\tag numbering)
- eqs: a report.Equations carrying the numbering across the whole render
- derivative_notation, mul_symbol: equation rendering, as for a single experiment
- reorder: print each equation's terms in SymPy's canonical order rather than as written
</%doc>
<%
from tvbo.report import document as report
from tvbo.specify.records import slot_of

families = report.model_families(experiments)
part_of = lambda e: str(slot_of(e, 'part', 'main'))
in_part = lambda e: part == 'all' or part_of(e) == part
part_experiments = [e for e in experiments if in_part(e)]
heading = '#' * max(1, int(level))
own = '-supplementary' if part == 'supplementary' else ''
%>\
<%def name="equations(model, keys=None)">\
% for name, ltx in report.model_equations(model, 'state', derivative_notation, mul_symbol, reorder):
% if keys is None or name in keys:
${eqs.block(ltx, model, name)}
% endif
% endfor
</%def>\
<%def name="derived(model, keys=None)">\
<% items = [pair for kind in ('derived', 'derived_parameters') for pair in report.model_equations(model, kind, derivative_notation, mul_symbol, reorder)] %>\
% if items and (keys is None or any(n in keys for n, _ in items)):

where

% for name, ltx in items:
% if keys is None or name in keys:
${eqs.block(ltx, model, name)}
% endif
% endfor
% endif
</%def>\
<%def name="functions(model)">\
% for name, ltx in report.model_equations(model, 'functions', derivative_notation, mul_symbol, reorder):

${eqs.block(ltx, model, name)}
% endfor
</%def>\
% for family in families:
<%
members = [e for e in family.experiments if in_part(e)]
name = slot_of(family.base.model, 'name', family.label)
section = 'sec-model-' + report.section_slug(name)
%>\
% if members:
% if part == 'supplementary' and any(part_of(e) == 'main' for e in family.experiments):
<% caption = f"Supplementary experiments using the {family.label}. Quantities identical across its experiments are stated with the model and omitted here." %>\

${heading} ${family.label}${eqs.heading_anchor(section + own)}

The ${family.label} and its variants are described with the main experiments, in ${f"@{section}" if fmt == 'qmd' else "the main Methods"}.
% else:
<% caption = f"Experiments using the {family.label}. Quantities identical across them are stated above and omitted here." %>\

${heading} ${family.label}${eqs.heading_anchor(section)}

% if slot_of(family.base.model, 'description', None):
${slot_of(family.base.model, 'description').strip()}

% endif
${equations(family.base.model)}\
${derived(family.base.model)}\
${functions(family.base.model)}\
% if slot_of(family.base.model, 'events', None):

${report.captioned(report.event_table(slot_of(family.base.model, 'events'), derivative_notation, report.symbol_scope(family.base.model), reorder=reorder),
                   f"Events of the {family.label}: stimuli, resets and the conditions that fire them.",
                   f"events-{name}", fmt, eqs)}\
% endif

${report.captioned(report.symbol_table(family.base.model, report.study_sweeps(family.experiments),
                                       report.coupling_of(family.experiments), report.node_parameters(family.experiments), eqs),
                   f"Symbols of the {family.label}, including those its coupling introduces.",
                   f"model-{name}", fmt, eqs)}\
% for variant in family.variants:
<% changed = variant.delta.eq_svars | variant.delta.dvars %>\

${report.variant_sentence(variant, eqs, family.base.model)}
% if changed:

${equations(variant.model, changed)}\
${derived(variant.model, changed)}\
% endif
% endfor

${report.captioned(report.variant_parameter_table(family),
                   f"Parameters the variants of the {family.label} change; everything else is as above.",
                   f"variants-{name}", fmt, eqs)}\
% if report.coupling_of(family.experiments):

${report.coupling_prose(family.experiments, eqs, reorder)}
% endif
% endif

${report.captioned(report.experiment_table(members, family.shared_parameters, orient), caption, f"experiments-{name}{own}", fmt, eqs)}\
% endif
% endfor
## Each experiment's paragraph prints once, after all family cards — a heterogeneous experiment belongs to several families, and printing per family duplicated it per component card. Sibling depth of the family cards, not one below: an experiment is no longer filed under a single model.
% for exp in part_experiments:

${heading} Experiment ${slot_of(exp, 'id', '')}: ${report.experiment_title(exp)}${eqs.heading_anchor('sec-experiment-' + report.section_slug(slot_of(exp, 'id', '')))}

${report.settings_sentence(exp)}
% if slot_of(exp, 'description', None):

${slot_of(exp, 'description').strip()}
% endif
% endfor
<% obs = report.observation_table(part_experiments) %>\
% if obs.table:

${heading} Recorded output

${report.captioned(obs.table, "What each experiment records, and how it is reduced."
                              + (f" Throughout, {obs.shared}." if obs.shared else ""),
                   f"observations{own}", fmt, eqs)}\
% if obs.notes:

${obs.notes}
% endif
% endif
