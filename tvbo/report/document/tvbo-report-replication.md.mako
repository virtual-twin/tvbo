<%doc>
Replication report
==================

One def per part of the outline (`study_documents/replication_report.yaml` of the curated database), named as the outline names it and rendered by `tvbo.report.document.replication.ReplicationReport.part` with the report as `r`. `source` writes the outline itself as the `report.qmd` a study starts from.
</%doc>
<%!
from tvbo.run.analysis.targets import CONFIDENCE, INCONCLUSIVE, NOT_REPLICATED, NOT_TESTED, OPEN, REPLICATED, asked_for
from tvbo.specify.sources.quantities import as_text
from tvbo.report.plot.divergences import EFFECTS, RINGS, SECTORS
from tvbo.report.plot.replication import panels
from tvbo.specify.records import as_list
from tvbo.report.document.replication import definitions, number
from tvbo.report.document.values import greek_latex, listed, plural as plural, spelled, unit_text
from tvbo.report.document.recorded import crossref_div
from tvbo.report.document.tables import md_table

LEVEL, BETWEEN = (f"{share:.0%}".replace("%", " %") for share in (CONFIDENCE, 2 * CONFIDENCE - 1))
DECISIVE = ("number", "verdict")
SOURCES = {"axis_read": ", read from the axis", "rederived": ", derived"}
RELATIONS = {"gt": ">", "ge": r"\ge", "lt": "<", "le": r"\le", "eq": "="}


def capital(text):
    """*text* with a capital first letter, unless it starts with a symbol such as ``a_d``."""
    return text if set(text.partition(" ")[0]) & set("_^") else text[:1].upper() + text[1:]


def criterion(op, bound):
    return f"${RELATIONS[as_text(op)]}$\N{NO-BREAK SPACE}" + (f"`{bound}`" if isinstance(bound, str) else number(bound))


def required(test, bounds, basis=False):
    """What *test* asks of its value: each criterion with its bound, read from *bounds* or as declared, and with *basis* where the bound comes from."""
    stated = zip(as_list(test.criteria), bounds or [c.bound for c in as_list(test.criteria)])
    return listed(criterion(c.op, b) + (f" ({c.basis or 'basis not recorded'})" if basis else "") for c, b in stated)


def rests_on(r, d):
    return f"the result depends on an open question, {r.named(d)}"


def cited(r, entry):
    """The citation of the paper with the pages and the figures *entry*, a claim or a finding, is read from."""
    return f"[@{r.cited_as(entry)}, {entry.locus}]" if entry.locus else "(no place recorded)"


def sourced(r, claim):
    """The statement of *claim* as a sentence that ends in its citation."""
    return f"{sentence(claim.statement).rstrip('.')} {cited(r, claim)}."


def clause(title):
    """A *title* as it stands inside a sentence; a first word with a capital or a digit after its first letter (EEG, N1) and an abbreviated one (Fig.) keep their capital."""
    first = title.split(" ", 1)[0]
    return title if first.endswith(".") or not (first[1:].islower() or first == "A") else title[:1].lower() + title[1:]


def told(entries, r, lead=""):
    """The titles of *entries* as clauses of one sentence, each after *lead*."""
    return listed(f"{lead}{clause(r.titled(e))}" for e in entries)


OUTCOMES = {NOT_REPLICATED: "not replicated", INCONCLUSIVE: "left inconclusive", NOT_TESTED: "not tested"}


def tally(r, central, kind, origin):
    """How the claims of one *kind*, those with or without a place in the title or the abstract, were judged: how many are replicated first, up to four main ones by name, then every other one by name."""
    claims = [t for t in r.targets if bool(t.claim.central) == central]
    held, many = r.of(REPLICATED, central=central), spelled(len(claims))
    named = f": {told(held, r, 'that ')}" if central and 0 < len(held) <= 4 else ""
    if len(held) == len(claims):
        lead = f"The {kind}, {origin}, is replicated" if len(claims) == 1 else f"{'Both' if len(claims) == 2 else f'All {many}'} {kind}s, {origin}, are replicated"
    else:
        lead = f"Of the {plural(len(claims), kind, words=True)}, {origin}, {spelled(len(held)) if held else 'none'} {'is' if len(held) < 2 else 'are'} replicated"
    others = [(OUTCOMES[verdict], group) for verdict in OUTCOMES if (group := r.of(verdict, central=central))]
    return " ".join([f"{lead}{named}.", *(f"The claim{'s' if len(group) > 1 else ''} {told(group, r, 'that ')} {'are' if len(group) > 1 else 'is'} {outcome}." for outcome, group in others)])


def claim_line(r, t, indent=""):
    """The list item of the claim of *t* at *indent*: its number, in bold for a claim of the title or the abstract, linked to its chapter, and our wording with the place in the paper."""
    link = f"[{t.id}](#sec-{str(t.id).lower()})"
    return f"{indent}- {f'**{link}**' if t.claim.central else link}: {sourced(r, t.claim)}"


def origin(p):
    """What the provenance *p* says its entity was taken from."""
    return listed([*as_list(p.derived_from), *as_list(p.references)]) if p and p.derived_from else "not recorded"


def sentence(text):
    text = greek_latex(text or "").strip()
    return text if not text else capital(text) if text[-1] in ".!?" else capital(text) + "."


def why(r, t):
    """The sentence that says why the claim of *t* is not tested or inconclusive, empty for a decided one."""
    verdict, tests = r.verdict(t), r.scores[str(t.id)]["tests"]
    if verdict == NOT_TESTED:
        failed = [x["detail"] for x in tests if x["value"] - x["value"] != 0 and not x.get("missing")]
        return sentence(t.reason or "; ".join(failed) or ("a run it needs is not finished" if tests else "no reason is recorded"))
    if verdict != INCONCLUSIVE:
        return ""
    wide = [x for x in tests if x["outcome"] == OPEN]
    reasons = [f"the {LEVEL} bounds include values that pass and values that fail in {spelled(len(wide))} of {spelled(len(tests))} tests" if len(tests) > 1 else f"the {LEVEL} bounds include values that pass and values that fail"] if wide else []
    reasons += [rests_on(r, d) for d in r.unsettling(t)]
    return sentence(", and ".join(reasons))
%>\
<%def name="source(outline)">\
<!-- This file is yours to edit. Each cell prints one part of the report from the recipe, or a text you write. Write a text either in the recipe, under `report_texts:`, or here in place of its cell; sections of your own can be added anywhere. The last cell checks that nothing the report needs is missing. -->

```{python}
#| label: setup
from pathlib import Path

from tvbo.report.document.replication import open_report
from tvbo.specify.sources.study_layout import study_root

REPORT = open_report(study_root(Path.cwd()))
```
% for section in outline.sections:

${"#" * section.level} ${section.title}
%   for block in as_list(section.blocks):
%     if block.shows:

```{python}
#| output: asis
REPORT.show("${as_text(block.shows)}")
```
%     else:

<!-- ${block.prompt} (${block.length}) -->
```{python}
#| output: asis
REPORT.text("${block.anchor}")
```
%     endif
%   endfor
% endfor

```{python}
#| output: asis
REPORT.close()
```
</%def>\
<%def name="procedure(r)">
<%
runs = len(r.experiments_of(True))
p = r.study.provenance
origins = [*as_list(p.derived_from), *as_list(p.references)] if p else []
%>\
In this report we replicate that study. We wrote its model, its experiments and its analyses anew as one TVB-O specification and test the claims of the paper with ${plural(runs, "experiment", words=True)}.\
% if origins:
 The specification is based on ${listed(origins)}.
% endif
</%def>\
<%def name="verdicts(r)">
<% further = [t for t in r.targets if not t.claim.central] %>\
% if len(further) < len(r.targets):
${tally(r, True, "main claim", "which the title and the abstract of the paper make")}

% endif
% if further:
${tally(r, False, "further claim", "which we took from its text")}\
% endif
<%
whole, partly = r.redrawn
def named(figures): return f"{'Figure' if len(figures) == 1 else 'Figures'} {listed(figures)}"
def be(figures): return "is" if len(figures) == 1 else "are"
%>\
% if whole:
 ${named(whole)} of the paper ${be(whole)} drawn again from our own results${f", {named(partly)} in part" if partly else ""}.\
% elif partly:
 ${named(partly)} of the paper ${be(partly)} drawn again in part from our own results.\
% endif
</%def>\
<%def name="difficulties(r)">
<%
decisive, unknown = ([d for d in r.divergences if as_text(d.effect) == effect] for effect in ("verdict", "unknown"))
%>\
% if not r.divergences:
We found no place where our setup differs from the one the paper describes.\
% else:
Our setup differs from the one the paper describes, or had to be chosen because the paper leaves it open, in ${plural(len(r.divergences), "place", words=True)}. \
% if decisive:
In ${spelled(len(decisive))} of them the other choice would change a verdict: ${told(decisive, r)}.\
% else:
In none of them ${"is the other choice known to" if unknown else "would the other choice"} change a verdict.\
% endif
% if unknown:
 What the other choice changes is not known for ${told(unknown, r)}.\
% endif
% endif
% if r.findings:
 We also record ${plural(len(r.findings), "finding", words=True)} about the original itself, which enter${"s" if len(r.findings) == 1 else ""} no verdict.\
% endif
</%def>\
<%def name="framework(r)">
<%
main = [claim for _, claims in r.themes for claim, _ in claims]
details = [t for _, claims in r.themes for _, nested in claims for t in nested]
numbered = [f"the {one if len(entries) == 1 else many} {r.ids(entries)}" for one, many, entries in (("target", "targets", main), ("divergence", "divergences", r.divergences), ("finding about the original", "findings about the original", r.findings)) if entries]
example = next((t for t in r.targets if t.status is None and as_list(t.tests)), None)
%>\
We follow the TVB-O framework for replications, whose terms the TVB-O ontology defines. ${" ".join(definitions())} ${f"This report has {listed(numbered)}." if numbered else ""}${f" {capital(plural(len(details), 'further target', words=True))} detail{'' if len(details) != 1 else 's'} or support{'' if len(details) != 1 else 's'} one of these, such as {details[0].id} for {details[0].elaborates}." if details else ""}
% if example:
<% test, scored = as_list(example.tests)[0], r.scores[str(example.id)]["tests"][0] %>\

The target ${example.id}, for example, holds the claim "${example.claim.statement.strip().rstrip(".")}". ${"Its test" if len(as_list(example.tests)) == 1 else f"The first of its {spelled(len(as_list(example.tests)))} tests"} measures the ${scored["label"]}, and its criterion is ${required(test, scored["bounds"])}.
% endif
</%def>\
<%def name="claims(r)">
<% nested = any(details for _, claims in r.themes for _, details in claims) %>\
We read the claims of the paper as the following sentences${", grouped by theme" if any(theme for theme, _ in r.themes) else ""}. Each ends with the place in the paper it is read from; the specification records the paper's own words.${" A claim that details or supports another stands below it." if nested else ""} A number in bold marks a claim of the title or the abstract; the others are results of the text that a figure or a number shows.
% for theme, claims in r.themes:

% if theme:
**${theme}**

% endif
% for claim, details in claims:
${claim_line(r, claim)}
% for detail in details:
${claim_line(r, detail, " " * 4)}
% endfor
% endfor
% endfor
</%def>\
<%def name="terms(r)">
**Verdict.** Each claim is judged by *deciding tests*, which measure what its sentence says. It is *replicated* if all of them pass, *not replicated* if one fails, and *not tested* if we did not run what it needs, for the reason we give. It is *inconclusive* if we ran the tests and they do not settle it, because a result is too uncertain or because an open divergence could change the verdict. A test asks for a *direction*, where the measured value has to be above or below zero, for a *threshold*, where it has to be above or below another number, or for a *range*, where it has to lie between two. Where the claim states a direction, a test passes when the one-sided ${LEVEL} confidence bound of the measured value lies beyond the claim's own bound. Bounds come from the spread between the runs, or from resampling the runs. The tables give the lower and the upper one-sided bound, so ${BETWEEN} of repetitions would fall between them. Where neither was computed, the value itself is compared, and the table gives its bounds as not known. A verdict rests on three premises: that we read the claim correctly, that the tests decide it, and that our setup agrees with the described one. It is a statement about the result of the paper, not about the brain.

**Values of the original.** Numbers the claim itself does not state are compared, and do not change its verdict. They are taken from the text, or read from a figure, which adds the reading error given with ±. Where a number depends on random draws, we give the range in which the average of as many runs as the paper made would fall in ${LEVEL} of all repetitions, judged from the spread of our own runs. A value of the original outside this range differs by more than chance explains, which does not mean that the difference matters. About one value in twenty lies outside by chance alone.

**Divergence.** For each divergence we state which sides differ (the paper and its code, or our setup and the paper) or that the paper is unclear, where in the setup it lies (${listed(v.lower() for v in SECTORS.values())}), and what it changes (nothing, a number or a verdict, as far as that is known). It ends as *answered* if the verdicts stand, as a *limit* if they hold with a restriction, or as *open* if something that does not exist yet would settle it.
</%def>\
<%def name="data(r)">
<%
def people(p):
    if not p or p.participants is None:
        return ""
    return f"{p.participants}, {'averaged' if p.averaged else 'individual'}"
%>\
% if r.inputs:
The study reads the following data.

${crossref_div("tbl-inputs", md_table(["Data", "Taken from", "Licence", "Participants"], [[name, origin(p), (p.license if p else None) or "not recorded", people(p)] for name, p in r.inputs], aligns=["l"] * 4), "Data the study reads.")}
% if r.averages:

The averages over participants are read as they are. The step from the measurements to these averages is not repeated here.
% endif
% else:
The study reads no external data.
% endif
</%def>\
<%def name="software(r)">
<% study = r.study.provenance %>\
% if study and as_list(study.derived_from):
The specification is derived from ${origin(study)}.

% endif
% if r.software:
${crossref_div("tbl-software", md_table(["Step", "Tools"], [[step, ", ".join(f"{tool} {version}" for tool, version in tools)] for step, tools in r.software.items()], aligns=["l"] * 2), "Software the study was made with.")}

% endif
% if not (study and as_list(study.activities)):
Which software wrote the specification is not recorded.
% endif
</%def>\
<%def name="tested_methods(r, **options)">
% if not r.experiments_of(True):
No test reads an experiment of this study.
% endif
${r.methods(r.experiments_of(True), **options)}
</%def>\
<%def name="models(r)">
${tested_methods(r, shows=("models",))}
</%def>\
<%def name="experiments(r)">
${tested_methods(r, shows=("experiments",), tests=r.tests_of, prefix="run-")}
</%def>\
<%def name="further_experiments(r)">
<% rest = r.experiments_of(False) %>\
% if rest:
No deciding test reads the following experiments.

${r.methods(rest, known=r.experiments_of(True), shows=("models", "experiments"), prefix="further-")}
% else:
Every experiment is read by a deciding test.
% endif
</%def>\
<%def name="assessment(r)">
<% untestable = [t for t in r.targets if t.status is None and not as_list(t.tests)] %>\
% if untestable:
No deciding test could be made from the runs of this study for these claims, whose chapters say what is missing: ${"; ".join(r.named(t) for t in untestable)}.
% endif
% for t in r.targets:
% if t.status is None and as_list(t.tests):

**${r.named(t)}**

% for test, scored in zip(as_list(t.tests), r.scores[str(t.id)]["tests"]):
- ${capital(scored["label"])}: ${required(test, scored["bounds"], basis=True)}. ${sentence(test.rationale)}
% endfor
% endif
% endfor
</%def>\
<%def name="overview(r)">
<%
def measured(x):
    return f"{capital(x['label'])}: **{number(x['value'], 3)}**" + (f" ({number(x['lower'], 3)} to {number(x['upper'], 3)})" if x["lower"] == x["lower"] and x["lower"] != x["upper"] else "")

def agreeing(t):
    printed = r.printed.get(str(t.id), [])
    known = [p for p in printed if p["inside"] is not None]
    return f"{sum(p['inside'] for p in known)} of {len(known)}" if known else "no range" if printed else ""

def verdict_row(t):
    row = [f"[{t.id}](#sec-{str(t.id).lower()})", r.titled(t), capital(r.verdict(t))]
    if r.verdict(t) == NOT_TESTED:
        return [*row, why(r, t), "", agreeing(t)]
    test, x = r.deciding(t)
    return [*row, " ".join(filter(None, [measured(x) + "."] + [sentence(rests_on(r, d)) for d in r.unsettling(t)])), f"{capital(asked_for(test))}: {required(test, x['bounds'])}", agreeing(t)]

rows = [row for theme, claims in r.themes for row in [*([["", f"**{theme}**", "", "", "", ""]] if theme else []), *(verdict_row(t) for claim, details in claims for t in (claim, *details))]]
captions = {
    "claims": "The claims by theme, with the number of each in the colour of its verdict, bold for a claim of the title or the abstract. A claim that details another is joined to it",
    "values": "How far our numbers lie from those of the original, by claim, where we can state the range in which we expect the number of the original (line): blue where it lies in the range, orange where it does not",
    "divergences": "The divergences by place (sector), by the two sides that differ (ring) and by what they change (colour), with their numbers in the register of the Supplement",
}
%>\
% if not r.targets:
The study declares no claim to test yet.
% else:
![How the replication turned out. ${" ".join(f"**{letter}** {captions[panel]}." for letter, panel in zip("abc", panels(r)))}](${r.outcome_figure()}){#fig-replication width=100%}

@tbl-verdicts gives the number behind each verdict.

${crossref_div("tbl-verdicts", md_table(["", "Claim", "Verdict", "Measured", "Required", "Values of the original"], rows, aligns=["l"] * 6, col_floor=5), f"Verdicts on the claims. Measured is the value of the test that fails or decides nothing, or of the first test where all pass, with its {LEVEL} bounds where it depends on chance; the Results list every test. The last column counts how many numbers of the original lie in the range we expect them in.")}
% endif
</%def>\
<%def name="divergence_list(r, entries)">
% for d in entries:

**${r.named(d)}.** ${" ".join(filter(None, [f"{side}: {sentence(text)}" if text else "" for side, text in (("Paper", d.paper), ("Code", d.code), ("Ours", d.ours))] + [sentence(d.evidence)]))} *Changes ${EFFECTS[as_text(d.effect)]}; ${as_text(d.outcome) or 'outcome not recorded'}.*
% endfor
</%def>\
<%def name="divergences(r)">
<% decisive = [d for d in r.divergences if as_text(d.effect) in DECISIVE] %>\
% if r.divergences:

@fig-replication shows all divergences by place and by what they change, and @tbl-divergences lists them.

% if decisive:
The following change a number or a verdict.
${divergence_list(r, decisive)}
% else:
None of them ${"is known to change" if any(as_text(d.effect) == "unknown" for d in r.divergences) else "changes"} a number or a verdict.
% endif
% if not any(as_text(d.between) == "paper_and_code" for d in r.divergences):

No divergence between the paper and its code is listed. Where no code was released, such divergences may exist and cannot be seen.
% endif
% else:
No divergence is recorded.
% endif
</%def>\
<%def name="register(r)">
% if r.divergences:
${crossref_div("tbl-divergences", md_table(["", "Divergence", "Between", "Where", "Changes", "Outcome"], [[str(d.id), d.label, RINGS[as_text(d.between)], SECTORS[as_text(d.where)].lower(), EFFECTS[as_text(d.effect)], as_text(d.outcome)] for d in r.divergences], aligns=["l"] * 6), "All divergences. Those that change a number or a verdict are described in the Results, the others below.")}
${divergence_list(r, [d for d in r.divergences if as_text(d.effect) not in DECISIVE])}
% else:
No divergence is recorded.
% endif
</%def>\
<%def name="chapters(r)">
% for theme, claims in r.themes:

${"##"} ${theme or "The claims one by one"}

% for t in (t for claim, details in claims for t in (claim, *details)):
<%
key = str(t.id)
tests, printed, uncompared, concerned = r.scores[key]["tests"], r.printed.get(key), r.uncompared.get(key), r.divergences_of(t)
%>
${"###"} ${r.named(t)} {#sec-${key.lower()}}

${sourced(r, t.claim)}

**${capital(r.verdict(t))}.** ${why(r, t)}
% if tests:

${crossref_div(f"tbl-tests-{key.lower()}", md_table(["Deciding test", "Measured", f"{LEVEL} bounds", "Required", "Outcome"], [[capital(x["label"]), number(x["value"]) if x["value"] == x["value"] else "", f"{number(x['lower'])} to {number(x['upper'])}" if x["lower"] == x["lower"] else "not known" if x["drawn"] else "", required(d, x["bounds"]), x["outcome"]] for d, x in zip(as_list(t.tests), tests)], aligns=["l", "r", "r", "r", "l"]), f"Deciding tests of {t.id}.")}
% endif
% if printed:
${printed_values(r, t, printed)}
% endif
% if uncompared:

Not compared yet, because a result is missing or cannot be read: ${"; ".join(r.quantity_name(name) for name in uncompared)}.
% endif
% if t.description:

${t.description.strip()}
% endif
% for figure in r.placed_figures.get(key, []):

${r.figure_block(figure)}
% endfor
% if r.shown_elsewhere(t):

See also ${listed(f"@{r.figure_anchor(f)}" for f in r.shown_elsewhere(t))}.
% endif
% if concerned:

Divergences that concern this claim: ${"; ".join(r.named(d) for d in concerned)}.
% endif
% endfor
% endfor
</%def>\
<%def name="printed_values(r, t, printed)">
<%
outside = [p for p in printed if p["inside"] is False]
unknown = [p for p in printed if p["inside"] is None]
known = len(printed) - len(unknown)
rangeless = {}
for p in unknown:
    counted = r.quantities[p["quantity"]].published.runs is not None
    reason = "ours is not stored run by run, which would show how far it varies" if counted else "the original does not say over how many runs it was taken"
    rangeless.setdefault(reason, []).append(r.quantity_name(p["quantity"]))

def missed(p):
    return f"{r.quantity_name(p['quantity'])} (ours is {number(abs(p['reproduced'] - p['published']), 2)} {'higher' if p['reproduced'] > p['published'] else 'lower'})"

def taken(p):
    published = r.quantities[p["quantity"]].published
    return f"{published.locus or 'not recorded'}{SOURCES.get(as_text(published.provenance), '')}"

def span(p):
    if p["inside"] is None:
        return "not known"
    if p["low"] != p["high"]:
        return f"{number(p['low'])} to {number(p['high'])}"
    return "the same in all runs" if r.quantities[p["quantity"]].reproduced.over else "no chance involved"
%>\
% if known:
% if not outside:
${"The value of the original agrees" if known == 1 else "The values of the original agree"} with ours.\
% else:
${"The value of the original differs" if known == 1 else "Of the values of the original, these differ" if len(outside) < known else "The values of the original differ"} from ours by more than ${"rounding explains" if all(p["low"] == p["high"] for p in outside) else "chance and rounding explain"}: ${"; ".join(missed(p) for p in outside)}.\
% endif
% endif
% for reason, group in rangeless.items():
 No range can be given for ${listed(group)}, because ${reason}.\
% endfor


${crossref_div(f"tbl-printed-{str(t.id).lower()}", md_table(["Quantity", "Unit", "Original", "Taken from", "Ours", f"{LEVEL} range"], [[r.quantity_name(p["quantity"]), unit_text(r.quantities[p["quantity"]].unit), number(p["published"]) + (f" ± {number(error)}" if (error := r.quantities[p["quantity"]].published.uncertainty) else ""), taken(p), number(p["reproduced"]), span(p)] for p in printed], aligns=["l", "l", "r", "l", "r", "r"]), f"Values of the original and ours for {t.id}.")}
</%def>\
<%def name="limits(r)">
<%
leads = {"limit": "The verdicts hold only with these restrictions", "open": "These questions stay open"}
restricting = [(lead, group) for outcome, lead in leads.items() if (group := [d for d in r.divergences if as_text(d.outcome) == outcome])]
unsettled = [(verdict, group) for verdict in (INCONCLUSIVE, NOT_TESTED) if (group := r.of(verdict))]
drawn = [t for t in r.targets if any(x["drawn"] for x in r.scores[str(t.id)]["tests"])]
%>\
% for lead, group in restricting:

${lead}: ${"; ".join(r.named(d) for d in group)}.
% endfor
% for verdict, group in unsettled:

${capital(verdict)}, for the reasons in @tbl-verdicts: ${"; ".join(r.named(t) for t in group)}.
% endfor
% if drawn:

At least one test of these claims reads a value that depends on random numbers, in the runs it is computed from or in runs before them, and states no bounds for it, because how far it varies between repetitions was not computed: ${"; ".join(r.named(t) for t in drawn)}.
% endif
% if r.averages:

These data enter as averages over participants, so the replication covers the model and not the step from the measurements to the averages, and an error in that step would not be seen: ${"; ".join(r.averages)}.
% endif
% if not (restricting or unsettled or drawn):
No divergence restricts a verdict, and every claim is decided.
% endif
</%def>\
<%def name="findings(r)">
% if r.findings:
These concern the original itself. They do not enter a verdict.

% for f in r.findings:
**${r.named(f)}.** ${sentence(f.description)} ${cited(r, f)}

% endfor
% else:
None.
% endif
</%def>\
<%def name="further_figures(r)">
% if r.placed_figures.get(""):
% for figure in r.placed_figures[""]:

${r.figure_block(figure)}
% endfor
% else:
Every figure stands with the claim it belongs to.
% endif
</%def>\
