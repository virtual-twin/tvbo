<%doc>
Study Methods Report
====================

One Methods section for a whole study, in this order: the settings the experiments share, the
main model of each family with its states, parameters and coupling, then each experiment with
its purpose, what it tests, how it is run where that differs and how its model differs from the
one it is closest to, then what the experiments record, and last a table that compares them.

Context Variables:
- experiments: the SimulationExperiment list to describe, in declared order
- part: 'main' | 'supplementary' | 'all' — which experiments carry their full paragraph and a row in the tables; 'supplementary' renders in full only the models no main experiment uses and refers to the main section for the others, so the two parts share no anchor
- shows: the blocks printed, of 'models', 'experiments' and 'comparison'
- known: ids of experiments whose models and shared settings the host document describes elsewhere; a family that holds one is not described again
- tests: the text naming what each experiment tests, by its id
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
ident = lambda e: str(slot_of(e, 'id', ''))
part_of = lambda e: str(slot_of(e, 'part', 'main'))
elsewhere = lambda e: ident(e) in known or (part == 'supplementary' and part_of(e) == 'main')
in_part = lambda e: (part == 'all' or part_of(e) == part) and ident(e) not in known
part_experiments = [e for e in experiments if in_part(e)]
shared = report.shared_settings([e for e in experiments if ident(e) in known] or experiments)
heading = '#' * max(1, int(level))
where = lambda f: f" (@sec-model-{report.section_slug(slot_of(f.base.model, 'name', f.label))})" if fmt == 'qmd' else ''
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
% if 'models' in shows and shared and not any(elsewhere(e) for e in experiments):

${report.shared_settings_sentence(shared)}
% endif
% for family in families:
<%
members = [e for e in family.experiments if in_part(e)]
name = slot_of(family.base.model, 'name', family.label)
section = 'sec-model-' + report.section_slug(name)
described = any(elsewhere(e) for e in family.experiments)
%>\
% if members and not described and ('models' in shows or known):

${heading} ${family.label}${eqs.heading_anchor(section)}

% if slot_of(family.base.model, 'description', None):
${slot_of(family.base.model, 'description').strip()}

% endif
${equations(family.base.model)}\
${derived(family.base.model)}\
${functions(family.base.model)}\
% if slot_of(family.base.model, 'events', None):

${report.captioned(report.event_table(slot_of(family.base.model, 'events'), derivative_notation, report.symbol_scope(family.base.model), reorder=reorder),
                   f"Events: stimuli, resets and the conditions that fire them. {family.label}.",
                   f"events-{name}", fmt, eqs)}\
% endif

${report.captioned(report.state_table(family.base.model), f"States. {family.label}.", f"states-{name}", fmt, eqs)}

${report.captioned(report.symbol_table(family.base.model, report.study_sweeps(family.base.experiments),
                                       report.coupling_of(family.experiments), report.node_parameters(family.experiments), eqs),
                   f"Parameters, including those of the coupling. {family.label}.",
                   f"model-{name}", fmt, eqs)}\
% if report.coupling_of(family.experiments):

${report.coupling_prose(family.experiments, eqs, reorder)}
% endif
% endif
% endfor
% if 'experiments' in shows:
% for ids, populations, connections in report.cell_networks(part_experiments):

${report.captioned(populations, f"Populations of the network of Experiment{'s' if ' ' in ids else ''} {ids}.", f"populations-{ids}", fmt, eqs)}

${report.captioned(connections, f"Connections of the network of Experiment{'s' if ' ' in ids else ''} {ids}.", f"connections-{ids}", fmt, eqs)}
% endfor
% for exp in part_experiments:

${heading} Experiment ${ident(exp)}: ${report.experiment_title(exp)}${eqs.heading_anchor('sec-experiment-' + report.section_slug(ident(exp)))}
% if slot_of(exp, 'description', None):

${slot_of(exp, 'description').strip()}
% endif
% if tests.get(ident(exp)):

*Tests* ${tests[ident(exp)]}.
% endif
<% run = report.settings_sentence(exp, shared) %>\
% if run:

*Run.* ${run}
% endif
% for family in families:
% if exp in family.base.experiments and (any(elsewhere(e) for e in family.experiments) or (len(families) > 1 and 'comparison' not in shows)):

*Model.* ${family.label}${where(family)}.
% endif
% endfor
<% reused = report.models_reused(exp, families) %>\
% if reused:

*Model.* ${reused}
% endif
% for family, variant in report.model_changes(exp, families):
% if variant.experiments[0] is exp:
<%
changed = variant.change.eq_svars | variant.change.dvars
source = report.model_source(exp, family, variant, where(family))
settings = report.changed_parameters(variant)
%>\

*Model.* ${source}${f" with {settings}" if settings else ""}${" and with these equations." if changed and settings else " with these equations." if changed else "."}
% if changed:

${equations(variant.model, changed)}\
${derived(variant.model, changed)}\
% endif
% endif
% endfor
% endfor
<% obs = report.observation_table(part_experiments, [e for e in experiments if ident(e) in known]) %>\
% if obs.table:

${heading} What the experiments record

${report.captioned(obs.table, ("What the experiments record, apart from the quantities described above." if known else "What the experiments record.") + (f" Throughout, {obs.shared}." if obs.shared else ""),
                   f"records-{ident(part_experiments[0])}", fmt, eqs)}\
% endif
% endif
% if 'comparison' in shows:
% for family in families:
<% members = [e for e in family.experiments if in_part(e)] %>\
% if members:

${report.captioned(report.experiment_table(members, family.shared_parameters, orient),
                   f"The experiments compared, without what is identical across them. {family.label}.",
                   f"experiments-{slot_of(family.base.model, 'name', family.label)}{own}", fmt, eqs)}\
% endif
% endfor
% endif
