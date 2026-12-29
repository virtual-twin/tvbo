"""A `ScientificArgument`: its links, the checks of its rules, its formulas, its map and its exports to Micropublications and the Argument Interchange Format."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml
from rdflib import RDF, Graph
from typer.testing import CliRunner

from tvbo import ScientificArgument, SimulationExperiment, SimulationStudy
from tvbo.cli import app
from tvbo.report.checks.argument import argument_problems
from tvbo.report.checks.study import study_argument_problems
from tvbo.share.argument import AIF, MP, SCHEMES, TVBO
from tvbo.specify.sources.containers import analysis_container_path

ROOT = Path(__file__).parents[1]
EXAMPLE = ROOT / "docs/2-specify/desc-Deco2014_argument.yaml"

ARGUMENT = r"""
citekey: Toy2020
symbols:
  - {name: s, kind: item, description: a specification}
  - {name: r, kind: item, description: a result}
  - {name: p, kind: item, description: a setting}
  - {name: o, kind: item, symbol: 'o_{\mathrm{ext}}', description: a term}
  - {name: S, kind: set, description: the settings}
  - {name: Dep, kind: function, description: the settings of a result}
  - {name: Fields, kind: function, description: the fields of a specification}
  - {name: Custom, kind: function, description: its custom code}
  - {name: v, kind: quantity, description: the value of a setting}
  - {name: Complete, kind: property, description: a specification is complete, defined_by: Df1}
  - {name: is_linked_to, kind: property, description: is linked to something}
  - {name: maps_to, kind: relation, symbol: '\mapsto', description: is linked to}
definitions:
  - {id: Df1, term: Complete, statement: Every setting is declared.}
propositions:
  - {id: P1, role: premise, statement: Code differs from its paper., cites: [{citekey: X2000, doi: 10.1/x, locus: p. 1, taken: a case}]}
  - {id: P2, role: premise, statement: Papers are read., cites: [{citekey: Y2001, locus: p. 2, taken: a count}, {citekey: Z2002, locus: p. 3, taken: a doubt, bearing: disputes}]}
  - {id: L1, role: lemma, statement: A paper does not settle a study., follows_from: [P1, Df1], despite: [P2], inference: deduction}
  - {id: C1, role: claim, statement: A specification settles it., evidence: [R1], answers: [P1]}
  - {id: T1, role: thesis, statement: Specify studies., follows_from: [L1, C1], inference: conjunction}
evidence_items:
  - {id: R1, label: A run, description: two runs of one specification, comes_from: Fig. 1}
objections:
  - {id: O1, statement: It does not follow., attacks: [L1], aim: [inference], outcome: answered, replies: [{id: A1, statement: It does., follows_from: [C1]}]}
  - {id: O2, statement: It is false., attacks: [C1], aim: [conclusion], outcome: limit, replies: [{id: A1, statement: It holds for some.}]}
"""


@pytest.fixture
def argument():
    return ScientificArgument.from_string(ARGUMENT)


def changed(where: str, n: int, **slots):
    """The problems of the argument whose entry *n* of *where* has *slots* set, None removing one."""
    data = yaml.safe_load(ARGUMENT)
    entry = data[where][n]
    entry.update(slots)
    data[where][n] = {slot: value for slot, value in entry.items() if value is not None}
    return argument_problems(ScientificArgument.from_string(yaml.safe_dump(data)))


def test_an_argument_that_keeps_its_rules_has_no_problem(argument):
    assert argument_problems(argument) == []


def test_the_links_run_from_what_backs_to_what_it_backs(argument):
    assert ("P1", "follows_from", "L1") in argument.links()
    assert ("R1", "evidence", "C1") in argument.links()
    assert ("P2", "despite", "L1") in argument.links()
    assert ("C1", "answers", "P1") in argument.links()
    assert ("O1", "attacks", "L1") in argument.links()
    assert {("O1-A1", "replies", "O1"), ("C1", "follows_from", "O1-A1")} <= set(argument.links())


@pytest.mark.parametrize(
    ("where", "n", "slots", "problem"),
    [
        (
            "propositions",
            2,
            {"follows_from": ["P9"]},
            "L1: `follows_from` names P9, which is not a proposition or a definition of the argument",
        ),
        (
            "propositions",
            2,
            {"follows_from": ["R1"]},
            "L1: `follows_from` names R1, which is not a proposition or a definition of the argument",
        ),
        ("propositions", 2, {"follows_from": ["T1"]}, "an entry follows from itself"),
        ("propositions", 2, {"inference": None}, "L1: a lemma without `inference`"),
        ("propositions", 0, {"cites": None}, "P1: a premise without `cites`"),
        ("propositions", 0, {"cites": [{"citekey": "X2000", "locus": "p. 1"}]}, "P1: cites X2000 without `taken`"),
        ("propositions", 3, {"evidence": None}, "C1: a claim without `evidence`"),
        ("propositions", 3, {"answers": ["L1"]}, "C1: `answers` names L1, which is not a premise of the argument"),
        ("propositions", 3, {"role": None}, "C1: no role"),
        ("propositions", 3, {"id": None}, "no id: 'A specification settles it.'"),
        ("propositions", 3, {"id": "P1"}, "P1: declared 2 times"),
        ("evidence_items", 0, {"status": "pending"}, "R1: pending without `awaits`"),
        ("evidence_items", 0, {"comes_from": None}, "R1: shown, but nothing says where it is found"),
        ("objections", 0, {"attacks": ["C9"]}, "O1: `attacks` names C9, which is not an entry of the argument"),
        ("objections", 0, {"outcome": "open"}, "O1: open without `settled_by`"),
        (
            "objections",
            1,
            {"replies": [{"id": "A1", "statement": "x"}, {"id": "A1", "statement": "y"}]},
            "reply O2-A1: declared 2 times",
        ),
        ("evidence_items", 0, {"used": [{"output": "x"}]}, "R1: `used` names nothing that holds an array"),
        ("objections", 1, {"replies": None}, "O2: ends as limit without `replies`"),
        (
            "symbols",
            9,
            {"defined_by": "P1"},
            "symbol Complete: `defined_by` names P1, which is not a definition of the argument",
        ),
    ],
)
def test_every_broken_rule_is_named(where, n, slots, problem):
    assert any(problem in found for found in changed(where, n, **slots))


@pytest.mark.parametrize(
    ("formula", "latex"),
    [
        (
            "Exists(p, Dep(r), v(s, p) != v(r, p))",
            r"\exists\, p \in \mathrm{Dep}\left(r\right) : v\left(s, p\right) \neq v\left(r, p\right)",
        ),
        ("ForAll(p, Element(p, S))", r"\forall\, p : p \in S"),
        ("Subset(S, Union(S, S, S))", r"S \subseteq \left(S \cup S \cup S\right)"),
        ("is_linked_to(p)", r"\mathsf{is\_linked\_to}\left(p\right)"),
        ("maps_to(p, o)", r"p \mapsto o_{\mathrm{ext}}"),
        (
            {"lhs": "Complete(s, r)", "rhs": "Subset(Dep(r), Union(Fields(s), Custom(s)))"},
            r"\mathsf{Complete}\left(s, r\right) \iff \mathrm{Dep}\left(r\right) \subseteq \left(\mathrm{Fields}\left(s\right) \cup \mathrm{Custom}\left(s\right)\right)",
        ),
    ],
)
def test_a_formula_is_typeset_in_the_declared_symbols(formula, latex):
    data = yaml.safe_load(ARGUMENT)
    data["definitions"][0]["formula"] = formula
    argument = ScientificArgument.from_string(yaml.safe_dump(data))
    assert argument.formula_latex(argument.definitions[0]) == latex


@pytest.mark.parametrize(
    ("formula", "problem"),
    [
        ("Complete(s, q)", "uses q, which the argument does not declare as a symbol"),
        ("Known(s)", "uses Known, which the argument does not declare as a symbol"),
        ("And(Dep(r), Complete(s, r))", "expecting bool or Boolean"),
        ("maps_to(p)", "takes exactly 2 arguments"),
        ("ForAll(p, S)", "a statement about it"),
        ("Dep(r)", "neither true nor false"),
        ("open('x')", "uses open"),
        ("Subset(Dep(r), E)", "uses E, which"),
        ("N(s) > 1", "uses N, which"),
        ({"lhs": "Complete(s, r)"}, "a formula without `rhs`"),
        ({"lhs": "Complete(s, r)", "rhs": "v(s, p)"}, "is true or false and the other is not"),
    ],
)
def test_a_formula_that_states_nothing_in_the_declared_symbols_is_refused(formula, problem):
    assert any(problem in found for found in changed("propositions", 0, formula=formula))


def test_a_micropublication_argues_the_thesis_and_holds_the_rest(argument):
    graph = Graph().parse(data=argument.render("micropublication"), format="turtle")
    name = lambda entry: next(s for s in graph.subjects(RDF.type) if str(s) == f"urn:tvbo:argument:Toy2020:{entry}")  # noqa: E731
    whole = name("argument")
    assert set(graph.objects(whole, MP.argues)) == {name("T1")}
    assert (name("R1"), MP.dataSupports, name("C1")) in graph
    assert (name("P2-source1"), MP.supports, name("P2")) in graph
    assert (name("P2-source2"), MP.challenges, name("P2")) in graph
    assert (name("O1-A1"), MP.directlyChallenges, name("O1")) in graph
    assert (name("O2-A1"), MP.directlyChallenges, name("O2")) not in graph
    assert (name("L1"), TVBO.role, TVBO["PropositionRole#lemma"]) in graph


def test_the_argument_interchange_format_joins_statements_through_a_step_only(argument):
    graph = Graph().parse(data=argument.render("aif"), format="turtle")
    information = set(graph.subjects(RDF.type, AIF["I-node"]))
    assert not [(s, o) for s, o in graph.subject_objects() if s in information and o in information]
    for step in graph.subjects(RDF.type, AIF["RA-node"]):
        assert len(set(graph.objects(step, AIF.hasConclusion))) == 1
        assert set(graph.objects(step, AIF.hasPremise)) <= information and any(graph.objects(step, AIF.hasPremise))
    for conflict in graph.subjects(RDF.type, AIF["CA-node"]):
        assert len(set(graph.objects(conflict, AIF.hasConflictingElement))) == 1
        assert len(set(graph.objects(conflict, AIF.hasConflictedElement))) == 1


def test_an_objection_to_an_inference_conflicts_with_the_step(argument):
    graph = Graph().parse(data=argument.render("aif"), format="turtle")
    attacked = {str(o).rpartition(":")[2] for o in graph.objects(None, AIF.hasConflictedElement)}
    assert attacked == {"L1-step", "C1", "O1", "P2"}


def test_the_exported_schemes_are_those_the_schema_maps():
    schema = yaml.safe_load((ROOT / "schema/tvbo_argument.yaml").read_text(encoding="utf-8"))
    values = schema["enums"]["InferenceKind"]["permissible_values"]
    mapped = {kind: value["close_mappings"] for kind, value in values.items() if "close_mappings" in value}
    assert mapped == {kind: [f"aif:{scheme.fragment}"] for kind, scheme in SCHEMES.items()}


def test_an_objection_to_the_step_from_evidence_does_not_attack_the_claim(argument):
    argument.objections[1].aim = ["inference"]
    graph = Graph().parse(data=argument.render("aif"), format="turtle")
    attacked = {str(o).rpartition(":")[2] for o in graph.objects(None, AIF.hasConflictedElement)}
    assert "C1-evidence" in attacked and "C1" not in attacked


@pytest.mark.parametrize("format", ["micropublication", "aif"])
def test_a_name_an_iri_cannot_hold_is_encoded(argument, format):
    doi = "10.1002/(SICI)1097-0193(1996)4:1<1::AID-HBM1>3.0.CO;2-5"
    argument.doi, argument.propositions[0].cites[0].doi = f"https://doi.org/{doi}", doi
    argument.evidence_items[0].id = "R 1"
    argument.propositions[3].evidence = ["R 1"]
    names = {str(s) for s in Graph().parse(data=argument.render(format), format="turtle").subjects()}
    assert any(name.endswith("%3C1%3A%3AAID-HBM1%3E3.0.CO%3B2-5#R%201") for name in names)
    assert not any(name.count("https://doi.org/") > 1 for name in names)


def test_a_symbol_may_be_called_as_an_entry_is(argument):
    argument.symbols[0].name = "T1"
    assert argument_problems(argument) == []


def test_an_argument_without_a_name_is_not_exported(argument):
    argument.citekey = None
    assert any("neither `doi` nor `citekey`" in problem for problem in argument_problems(argument))
    with pytest.raises(ValueError, match="neither `doi` nor `citekey`"):
        argument.render("aif")


@pytest.mark.parametrize("format", ["mermaid", "micropublication", "aif"])
def test_an_experiment_is_not_written_as_an_argument(format):
    with pytest.raises(ValueError, match="writes a ScientificArgument"):
        SimulationExperiment(dynamics={"name": "x", "state_variables": {"x": {"equation": "-x"}}}).render(format)


def test_the_map_draws_every_entry_and_every_source(argument):
    drawn = argument.render("mermaid")
    assert all(f'["{entry.id}<br/>' in drawn for entry in argument.entries())
    assert all(f'(["{key}"])' in drawn for key in ("X2000", "Y2001", "Z2002"))


def test_a_label_of_the_map_keeps_its_signs(argument):
    argument.propositions[0].label = 'The model\'s #1 "rule" is a < b'
    assert "P1<br/>The model's #35;1 #quot;rule#quot; is a &lt; b" in argument.render("mermaid")


def test_the_example_of_the_documentation_holds_and_its_map_is_current():
    argument = ScientificArgument.from_file(EXAMPLE)
    assert argument_problems(argument) == []
    assert EXAMPLE.with_suffix(".mmd").read_text(encoding="utf-8") == argument.render("mermaid")


def test_the_commands_check_and_export_a_file(tmp_path):
    runner = CliRunner()
    checked = runner.invoke(app, ["validate", "argument", str(EXAMPLE)])
    assert checked.exit_code == 0, checked.output
    out = tmp_path / "argument.ttl"
    exported = runner.invoke(app, ["export", "aif", str(EXAMPLE), "-o", str(out)])
    assert exported.exit_code == 0, exported.output
    assert len(Graph().parse(out, format="turtle")) > 0
    broken = tmp_path / "broken.yaml"
    broken.write_text("tvbo_class: tvbo:ScientificArgument\npropositions: [{id: C1, role: claim, statement: It holds.}]\n")
    assert runner.invoke(app, ["validate", "argument", str(broken)]).exit_code != 0


def test_the_evidence_of_a_study_names_what_the_study_declares(tmp_path):
    (tmp_path / "desc-main_argument.yaml").write_text(
        "tvbo_class: tvbo:ScientificArgument\ncitekey: toy\n"
        "propositions: [{id: C1, role: claim, statement: It holds., evidence: [R1, R2, R3, R4]}]\n"
        "evidence_items:\n"
        "  - {id: R1, used: [{analysis: known, output: x}]}\n"
        "  - {id: R2, used: [{analysis: unknown, output: x}]}\n"
        "  - {id: R3, replication_target: T9}\n"
        "  - {id: R4, used: [{analysis: known, output: absent}]}\n"
    )
    recipe = tmp_path / "study.yaml"
    recipe.write_text(
        "title: Toy\nkey: toy\nexperiments: []\nargument: !include desc-main_argument.yaml\n"
        "analyses: [{name: known, callable: {name: f, module: m}}]\n"
    )
    study = SimulationStudy.from_file(recipe)
    waiting = study_argument_problems(study, tmp_path)
    assert waiting == [
        "argument: R2: reads analysis 'unknown', which the study does not declare",
        "argument: R3: names the replication target T9, which the study does not declare",
    ]
    xr.Dataset({"x": ("i", np.arange(3.0))}).to_netcdf(analysis_container_path(tmp_path, "known"), engine="h5netcdf")
    (missing,) = set(study_argument_problems(study, tmp_path)) - set(waiting)
    assert missing.startswith("argument: R4: cannot be read") and "absent" in missing
