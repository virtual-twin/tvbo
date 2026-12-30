# Copyright © 2024 Charité Universitätsmedizin Berlin.
# SPDX-License-Identifier: EUPL-1.2

"""The parts of a replication's report, written from the toy study of ``test_replication_targets.py``, and the outline they stand in."""

import pytest
import yaml

import tvbo
from tvbo.report.document import replication as R
from tvbo.specify.datamodel import ReplicationPart

from .test_replication_targets import STUDY, _couplings, toy  # noqa: F401

SETUP = """\
divergences:
  - {id: D1, label: Sign of the input, between: paper_and_code, where: equations, paper: it is subtracted, code: it is added, ours: added, effect: verdict, outcome: limit, evidence: the fit drops}
  - {id: D2, label: Initial state, between: paper_unclear, where: parameters, ours: zero, effect: none, outcome: answered, evidence: the result is the same}
original_findings:
  - {id: F1, label: Two changes at once, locus: Abstract, description: both differ, targets: [T3]}
"""


@pytest.fixture
def report(toy, tmp_path):  # noqa: F811
    _, results = toy
    (tmp_path / "dataset_description.json").write_text('{"Name": "Toy", "BIDSVersion": "1.10.1", "DatasetType": "study"}')
    spec = tmp_path / "toy.yaml"
    spec.write_text(STUDY.replace("  - id: T3\n", "  - id: T3\n    divergences: [D1]\n") + SETUP, encoding="utf-8")
    return R.ReplicationReport(tvbo.SimulationStudy.from_file(str(spec)), results)


def _again(report):
    """Forget what the tests of *report* gave, so that a changed study or result is read anew."""
    for name in ("evaluated", "scores", "printed", "uncompared"):
        report.__dict__.pop(name, None)


def test_the_outline_names_every_part_once():
    shown = [str(getattr(b.shows, "value", b.shows)) for s in R.outline().sections for b in s.blocks or [] if b.shows]
    assert sorted(shown) == sorted(p.value for p in ReplicationPart)


@pytest.mark.parametrize("part", [p.value for p in ReplicationPart])
def test_every_part_renders(report, part):
    text = report.part(part)
    assert text.strip() and "None" not in text and "nan" not in text


def test_a_part_the_outline_lacks_is_refused(report):
    with pytest.raises(ValueError, match="no part 'conclusion'"):
        report.part("conclusion")


def test_the_introduction_defines_the_terms_as_the_ontology_does(report):
    """Each definition is the one the schema gives the class, readable without the schema's field names, and stands before the ids it explains."""
    from tvbo.specify.datamodel import Criterion

    text = report.part("framework")
    assert "A [claim](https://w3id.org/tvbo/Claim) is a proposition that a publication asserts" in text
    assert text.count(Criterion.__doc__.strip().split(". ")[0][2:]) == 1
    assert "`" not in text
    assert "This report has the targets T1 to T5, the divergences D1 to D2 and the finding about the original F1." in text


def test_claims_stand_by_theme_with_those_that_elaborate_them_below(report):
    """The list, the table and the chapters share one order."""
    first, second, third, *_ = report.study.targets
    first.theme, second.theme, third.elaborates = "Rates", "Speed", first.id
    again = R.ReplicationReport(report.study, report.results)
    assert [str(t.id) for t in again.targets] == ["T1", "T3", "T2", "T4", "T5"]
    claims = again.part("claims")
    assert claims.index("**Rates**") < claims.index("[T1]") < claims.index("[T3]") < claims.index("**Speed**")
    assert [line[:5] for line in claims.splitlines() if "[T3]" in line] == ["    -"]
    assert claims.count(f"{first.claim.statement} [@{report.study.study_label()}, {first.claim.locus}].") == 1
    chapters = again.part("chapters")
    lines = chapters.splitlines()
    headings = [n for n, line in enumerate(lines) if line.startswith("#")]
    assert [lines[n].split("(")[-1].split(")")[0] for n in headings] == [
        "## Rates",
        "T1",
        "T3",
        "## Speed",
        "T2",
        "## The claims one by one",
        "T4",
        "T5",
    ]
    assert all(not lines[n - 1] for n in headings if n)
    assert "One further target details or supports one of these, such as T3 for T1." in again.part("framework")


def test_the_summary_counts_the_claims_of_the_title_and_the_abstract_apart_from_the_others(report):
    summary = report.part("verdicts")
    assert summary.startswith(
        "Both main claims, which the title and the abstract of the paper make, are replicated: that equal weights and that faster than the reference.\n\n"
    )
    assert "Of the three further claims, which we took from its text, one is replicated." in summary
    assert "The claims that waiting on a run and that out of scope are not tested." in summary


def test_the_summary_names_the_figures_of_the_paper_drawn_again(report, tmp_path):
    from tvbo.specify.datamodel import Figure, Panel

    report.figures_dir = tmp_path
    report.study.figures = [
        Figure(name=name) for name in ("fig-08_desc-speed", "fig-06_desc-drop", "fig-07_desc-missing", "fig-X1_desc-ours")
    ]
    for name in ("fig-08_desc-speed", "fig-06_desc-drop", "fig-X1_desc-ours"):
        (tmp_path / f"{name}.png").touch()
    assert "Figures 6 and 8 of the paper are drawn again from our own results." in report.part("verdicts")
    held = {"kind": "cartesian", "placeholder": "Not published."}
    report.study.figures[0].panels = {"a": Panel(panel_key="a", **held), "b": Panel(panel_key="b", kind="surface")}
    assert "Figure 6 of the paper is drawn again from our own results, Figure 8 in part." in report.part("verdicts")
    report.study.figures[1].panels = {"a": Panel(panel_key="a", **held)}
    assert "Figure 8 of the paper is drawn again in part from our own results." in report.part("verdicts")


def test_the_summary_says_which_study_it_speaks_of(report):
    """The original is described first, so the paragraph after it names the replication as its subject."""
    assert report.part("procedure").startswith("In this report we replicate that study. We wrote its model")


def test_an_open_divergence_that_reaches_a_verdict_leaves_the_claim_inconclusive(report):
    target = report.study.targets[2]
    assert report.verdict(target) == "replicated"
    _again(report)
    report.study.divergences[0].outcome = "open"
    assert report.verdict(target) == "inconclusive"
    reason = "**Inconclusive.** The result depends on an open question, Sign of the input (D1)."
    assert reason in report.part("chapters")
    assert "The result depends on an open question, Sign of the input (D1)." in report.part("overview")


def test_a_claim_that_is_not_tested_is_given_with_its_reason(report):
    assert "Not tested | The beta-band data are not released." in report.part(
        "overview"
    ) and "**Not tested.** The beta-band" in report.part("chapters")
    assert "Not tested | A run it needs is not finished." in report.part("overview")


def test_the_overview_gives_the_number_behind_a_verdict(report):
    """A passed claim shows its first test, a failed one the test that fails, each with what was required of it."""
    row = next(line for line in report.part("overview").splitlines() if line.startswith("| [T3]"))
    assert "| Replicated |" in row and "**0.9**" in row and "Threshold: $>$\N{NO-BREAK SPACE}0.5" in row
    _again(report)
    _couplings(report.results, constrained=0.1)
    declared, scored = report.deciding(report.study.targets[2])
    assert scored["outcome"] == "fails" and declared in report.study.targets[2].tests


def test_the_first_figure_has_a_panel_for_what_the_study_has(report):
    from tvbo.report.plot.replication import panels

    assert panels(report) == ["claims", "values", "divergences"]
    assert "**c** The divergences" in report.part("overview")
    report.divergences = []
    assert panels(report) == ["claims", "values"]
    assert "**c**" not in report.part("overview")


def test_an_open_divergence_that_changes_nothing_leaves_the_verdict(report):
    report.study.divergences[0].outcome, report.study.divergences[0].effect = "open", "none"
    assert report.verdict(report.study.targets[2]) == "replicated"


def test_greek_letters_of_a_claim_are_printed_as_formulas(report):
    report.study.targets[1].claim.statement = "fast for ρ > 2 and $\\alpha$ = 1"
    assert r"Fast for $\rho$ > 2 and $\alpha$ = 1 [@toy, Results]." in report.part("chapters")


def test_greek_letters_of_a_title_are_printed_as_formulas(report):
    """The typefaces of the printed report have no Greek, so a letter left as it is would be missing from a heading."""
    report.study.targets[1].label, report.study.divergences[0].label = "The α rhythm pauses", "Value of σ"
    text = "\n".join(report.part(part) for part in ("overview", "chapters", "difficulties", "register"))
    assert r"The $\alpha$ rhythm pauses" in text and r"alue of $\sigma$" in text and not set("ασ") & set(text)


def test_a_printed_value_keeps_its_digits(report):
    """A number of the paper stands in the report as the recipe states it, and a count in full."""
    quantity = next(
        q for t in report.study.targets for q in t.quantities if q.published and q.published.value and q.reproduced
    )
    quantity.published.value = 0.864213
    assert "| 0.864213 |" in report.part("chapters")
    assert [R.number(v) for v in (10236, 100000, 1e7, 0.864213)] == ["10236", "100000", r"$1 \times 10^{7}$", "0.8642"]


def test_a_result_that_is_not_a_number_is_named_as_the_reason_for_a_missing_range(report):
    from tvbo.report.document.replication_text import rangeless

    name = next(
        q.name for t in report.study.targets for q in t.quantities if q.published and q.published.value and q.reproduced
    )
    printed = [{"quantity": name, "published": 0.5, "reproduced": float("nan"), "inside": None}]
    assert rangeless(report, printed) == [(report.quantity_name(name), "ours is not a number")]


def test_a_printed_number_without_a_result_of_ours_is_named(report):
    """A comparison that waits for a run is not left out without a word."""
    chapter = report.part("chapters").split("(T4)")[1].split("\n### ")[0]
    assert "Not compared yet, because a result is missing or cannot be read: pending rho." in chapter


def test_a_title_inside_a_sentence_keeps_the_capital_of_an_abbreviation(report):
    report.study.targets[0].label, report.study.targets[1].label = "N1 follows the phase", "The EEG has a rhythm"
    assert "that N1 follows the phase and that the EEG has a rhythm" in report.part("verdicts")


def test_averages_over_participants_are_named_as_a_limit(report):
    """An input that holds means over people limits the replication, because nothing before the means is repeated."""
    assert "averages over participants" not in report.part("data") + report.part("limits")
    provenance = tvbo.specify.datamodel.Provenance(derived_from="a table", participants=45, averaged=True)
    report.inputs = [("Group connectivity", provenance)]
    assert "The step from the measurements to these averages is not repeated here." in report.part("data")
    assert "would not be seen: Group connectivity." in report.part("limits")


@pytest.mark.parametrize(
    "size,letters,width",
    [((100, 50), 0, 100), ((100, 120), 600, 100), ((100, 240), 0, 50), ((100, 120), 2000, 68), ((100, 120), 9000, 33)],
)
def test_a_tall_figure_leaves_room_for_its_caption(tmp_path, size, letters, width):
    from PIL import Image

    Image.new("L", size).save(tmp_path / "drawn.png")
    assert R.shown_width(tmp_path / "drawn.png", "x" * letters) == width


def test_a_failed_claim_is_named_in_the_summary(report):
    report.study.targets[2].claim.central = True
    _couplings(report.results, constrained=0.1)
    assert (
        "two are replicated: that equal weights and that faster than the reference. The claim that larger coupling is not replicated."
        in report.part("verdicts")
    )


def test_a_chapter_gives_one_verdict_and_lists_the_printed_values_apart(report):
    chapter = report.part("chapters").split("### Faster than the reference (T2)")[1].split("\n### ")[0]
    assert "**Replicated.**" in chapter and "Simulations run faster than the reference [@toy, Results]." in chapter
    assert "The values of the original differ from ours by more than rounding explains" in chapter
    assert "| Smallest ratio" in chapter and "passes" in chapter


def test_a_divergence_whose_effect_is_unknown_is_not_reported_as_harmless(report):
    """Neither the summary nor the Results claims that a verdict stands where it was never determined, and an unrecorded outcome is named as such."""
    report.study.divergences[0].effect, report.study.divergences[0].outcome = "unknown", None
    summary = report.part("difficulties")
    assert "In none of them is the other choice known to change a verdict." in summary
    assert "What the other choice changes is not known for sign of the input." in summary
    assert "None of them is known to change a number or a verdict." in report.part("divergences")
    assert "*Changes not known; outcome not recorded.*" in report.part("register")


def _experiments_report(tmp_path, experiments, tested):
    """The report of a study of *experiments*, each ``(model, step size)``, with one target per number in *tested* that reads that experiment."""
    declared = [
        {
            "id": n,
            "label": f"Run {n}",
            "dynamics": {
                "name": model,
                "parameters": {"k": {"value": 1.0}},
                "state_variables": {f"x_{model}": {"equation": {"rhs": f"-k*x_{model}"}}},
            },
            "integration": {"method": "Euler", "step_size": step, "duration": 100.0},
        }
        for n, (model, step) in enumerate(experiments, start=1)
    ]
    targets = [
        {
            "id": f"T{n}",
            "claim": {"statement": "it is positive"},
            "quantities": [{"name": f"q{n}", "reproduced": {"used": {"experiment": n, "output": "x"}, "reduce": "max"}}],
            "tests": [{"value": f"q{n}", "criteria": [{"op": "gt", "bound": 0}]}],
        }
        for n in tested
    ]
    (tmp_path / "dataset_description.json").write_text('{"Name": "Runs", "BIDSVersion": "1.10.1", "DatasetType": "study"}')
    spec = tmp_path / "runs.yaml"
    spec.write_text(yaml.safe_dump({"title": "r", "label": "r", "key": "r", "experiments": declared, "targets": targets}))
    return R.ReplicationReport(tvbo.SimulationStudy.from_file(str(spec)))


def test_a_further_experiment_states_where_it_differs_from_the_tested_ones(tmp_path):
    """What the further experiments share among themselves is said nowhere else, so each states it."""
    report = _experiments_report(tmp_path, [("A", 0.1), ("A", 0.1), ("A", 1.0), ("A", 1.0), ("A", 1.0)], tested=(1, 2))
    assert r"Euler at $\Delta t$ = 0.1 ms" in report.part("models")
    assert report.part("further_experiments").count(r"*Run.* Euler at $\Delta t$ = 1 ms.") == 3


def test_an_experiment_names_its_model_where_the_study_has_several(tmp_path):
    text = _experiments_report(tmp_path, [("A", 0.1), ("B", 0.1)], tested=(1, 2)).part("experiments")
    assert "*Model.* A (@sec-model-a)." in text and "*Model.* B (@sec-model-b)." in text


def test_a_study_without_targets_renders_as_a_draft(tmp_path, monkeypatch):
    """The recipe a replication is seeded with declares none yet; its experiments still stand with their model and settings."""
    report = _experiments_report(tmp_path, [("A", 0.1), ("A", 0.1)], tested=())
    printed = _run_source(R.source(), report, monkeypatch, "report_internal.qmd")
    assert "The study declares no claim to test yet." in printed and "- the recipe declares no target" in printed
    further = report.part("further_experiments")
    assert "{#sec-model-a}" in further and "Unless an experiment says otherwise" in further


def test_an_input_without_a_label_is_still_named_with_its_origin(tmp_path):
    _experiments_report(tmp_path, [("A", 0.1), ("A", 0.1)], tested=())
    recipe = yaml.safe_load((tmp_path / "runs.yaml").read_text())
    for entry in recipe["experiments"]:
        entry["network"] = {"nodes": [{"id": 0}, {"id": 1}], "provenance": {"derived_from": "a table", "participants": 45}}
    (tmp_path / "runs.yaml").write_text(yaml.safe_dump(recipe))
    report = R.ReplicationReport(tvbo.SimulationStudy.from_file(str(tmp_path / "runs.yaml")))
    assert [name for name, _ in report.inputs] == ["Network of Experiment 1"]
    assert "a table" in report.part("data")


def test_many_claims_of_one_theme_continue_on_further_lines():
    """Every claim stands once, in order, and no line is longer than its panel."""
    from tvbo.report.plot.replication import _GAP, _STEP, _lines

    lines = _lines([(n, [f"{n}a"]) for n in range(20)], 126)
    assert [target for line in lines for target, _ in line] == [t for n in range(20) for t in (n, f"{n}a")]
    assert len(lines) > 1 and all(
        _STEP + sum(_STEP + (0 if detail else _GAP) for _, detail in line[1:]) <= 126 for line in lines
    )


def test_the_figure_of_a_study_with_many_claims_is_drawn(report, tmp_path):
    from tvbo.report.plot.replication import draw

    report.themes = [("", [(target, []) for _ in range(8) for target in report.targets])]
    assert draw(report, tmp_path / "many.png").stat().st_size


def test_an_id_never_stands_without_its_title(report):
    text = "\n".join(report.part(p) for p in ("claims", "divergences", "findings", "limits", "chapters"))
    assert "Sign of the input (D1)" in text and "Two changes at once (F1)" in text
    assert text.count("(D1)") == text.count("Sign of the input (D1)")


def test_the_summary_carries_titles_without_ids(report):
    text = "\n".join(report.part(p) for p in ("verdicts", "difficulties"))
    assert (
        "sign of the input" in text
        and "We also record one finding about the original itself, which enters no verdict." in text
    )
    assert "(D1)" not in text and "(F1)" not in text


def test_a_divergence_is_described_once(report):
    everywhere = "\n".join(report.part(p.value) for p in ReplicationPart)
    assert everywhere.count("The fit drops.") == 1 and everywhere.count("The result is the same.") == 1


def _run_source(source, report, monkeypatch, document):
    """What the cells of a report's *source* print when Quarto renders *document*, without the setup cell that opens the report."""
    import contextlib
    import io

    monkeypatch.setenv("QUARTO_DOCUMENT_FILE", document)
    cells = [c.split("```")[0] for c in source.split("```{python}\n")[1:] if "label: setup" not in c]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for cell in cells:
            exec(cell, {"REPORT": report})  # noqa: S102
    return out.getvalue()


def test_the_scaffold_is_complete_once_its_texts_and_runs_are(report, monkeypatch):
    """A text comes from the recipe or stands in the source in place of its cell, a section of the author's own changes nothing, and a dropped part is named."""
    with pytest.raises(RuntimeError, match="the text 'background' is not written") as refused:
        _run_source(R.source(), report, monkeypatch, "report.qmd")
    assert "Waiting on a run (T4) waits for a run" in str(refused.value) and "not shown" not in str(refused.value)
    report.study.targets[3].status, report.study.targets[3].reason = "blocked", "no data"
    _again(report)
    report.study.report_texts = {
        n: tvbo.specify.datamodel.ReportText(name=n, text=f"About the {n}.") for n in ("original", "conclusion", "background")
    }
    report.shown, report.unwritten = set(), []
    edited = (
        R.source().replace('```{python}\n#| output: asis\nREPORT.text("synthesis")\n```', "Typed here.")
        + "\n# My own section\n"
    )
    assert "About the background." in _run_source(edited, report, monkeypatch, "report.qmd")
    report.shown = set()
    with pytest.raises(RuntimeError, match="the part 'limits' is not shown"):
        _run_source(edited.replace('REPORT.show("limits")', ""), report, monkeypatch, "report.qmd")


def test_the_internal_build_renders_an_unfinished_report_and_names_what_is_missing(report, monkeypatch):
    printed = _run_source(R.source(), report, monkeypatch, "report_internal.qmd")
    assert "To be written, four or five sentences" in printed and "**Not complete yet.**" in printed


def test_a_report_the_author_edited_is_overwritten_on_request_only(tmp_path):
    from typer.testing import CliRunner

    from tvbo.cli import app

    assert CliRunner().invoke(app, ["study", "init", "Toy2026", "--in", str(tmp_path), "-t", "replication"]).exit_code == 0
    path = R.report_path(tmp_path / "Toy2026")
    assert path.read_text(encoding="utf-8").strip() == R.source().strip()
    path.write_text("mine", encoding="utf-8")
    assert CliRunner().invoke(app, ["study", "report", str(tmp_path / "Toy2026")]).exit_code != 0
    assert path.read_text(encoding="utf-8") == "mine"
    with R.recipe_path(tmp_path / "Toy2026").open("a", encoding="utf-8") as recipe:
        recipe.write("\nreport_texts:\n  background: {text: Known.}\n")
    again = CliRunner().invoke(app, ["study", "report", str(tmp_path / "Toy2026"), "--force"])
    assert again.exit_code == 0
    assert path.read_text(encoding="utf-8") == R.source()
    assert "todo     synthesis" in again.output and "todo     background" not in again.output


def test_the_recipe_is_found_from_inside_the_study(tmp_path, monkeypatch):
    from tvbo.report.document.replication import recipe_path

    (tmp_path / "Study2020").mkdir()
    monkeypatch.chdir(tmp_path / "Study2020")
    assert recipe_path(".").name == "Study2020.yaml" == recipe_path(tmp_path / "Study2020").name
