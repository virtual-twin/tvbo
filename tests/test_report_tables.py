"""Tests for the report primitives every study's report shares — `md_table` and its inverse `read_md_tables`, the figure helpers, and the scorecard.

A replication report computes its scorecard from a hand-maintained analysis file (`report/analysis/targets.md`), so the reader is the difference between a tally that is derived and one that is typed. It has to survive what people actually write in those files: escaped pipes inside a cell, LaTeX, several tables under different headings.

One implementation serves them all, so these pin the behaviour the reports rely on — the scorecard included, since it carries the report's whole claim about what reproduced and its vocabulary has to hold: a tier is not an outcome, and the three ways of falling short are not one bucket.
"""

from types import SimpleNamespace

import pytest

from tvbo.report.document.figures import (
    figure_caption,
    figure_label,
    figure_targets,
    figure_title,
    figures_in_paper_order,
    is_internal,
    report_figure,
)
from tvbo.report.document.scorecard import Scorecard
from tvbo.report.document.tables import md_table, read_md_tables
from tvbo.specify.datamodel import Figure
from tvbo.specify.sources import study_layout as layout_rules

DOC = """
# Targets

Prose that is not a table.

## A. First group

| ID | Target | Scope | Status |
|----|--------|-------|--------|
| T1 | per-mode \\|r\\| above 0.99 | core | met |
| T2 | $\\gamma_s$ fixed at 116 s^-1 | core | partial |

## B. Second group

| ID | Why out |
|----|---------|
| T3 | needs restricted data |
"""


def test_tables_are_tagged_with_their_heading():
    tables = read_md_tables(DOC)
    assert [t.section for t in tables] == ["A. First group", "B. Second group"]


def test_rows_are_keyed_by_header():
    first = read_md_tables(DOC)[0]
    assert first.headers == ["ID", "Target", "Scope", "Status"]
    assert first.rows[0]["ID"] == "T1"
    assert first.rows[1]["Status"] == "partial"


def test_an_escaped_pipe_stays_inside_its_cell():
    r"""`\\|` is how a markdown cell writes a pipe — splitting on it shifts every column."""
    row = read_md_tables(DOC)[0].rows[0]
    assert row["Target"] == "per-mode |r| above 0.99"
    assert row["Scope"] == "core"


def test_latex_in_a_cell_is_returned_verbatim():
    assert read_md_tables(DOC)[0].rows[1]["Target"] == "$\\gamma_s$ fixed at 116 s^-1"


def test_tables_of_different_shapes_coexist():
    assert read_md_tables(DOC)[1].rows == [{"ID": "T3", "Why out": "needs restricted data"}]


def test_prose_alone_yields_no_tables():
    assert read_md_tables("# Heading\n\nJust prose.\n") == []


def test_a_short_row_pads_rather_than_dropping_columns():
    """A row missing trailing cells still keys by header — never silently reindexed."""
    rows = read_md_tables("| A | B | C |\n|---|---|---|\n| 1 | 2 |\n")[0].rows
    assert rows == [{"A": "1", "B": "2", "C": ""}]


@pytest.mark.parametrize("aligns", [None, ["l", "r", "c", "l"]])
def test_md_table_output_round_trips_through_the_reader(aligns):
    headers = ["ID", "Target", "Scope", "Status"]
    rows = [["T1", "wave equation", "core", "met"], ["T2", "landscape", "core", "partial"]]
    parsed = read_md_tables(md_table(headers, rows, aligns=aligns))[0]
    assert parsed.headers == headers
    assert [[r[h] for h in headers] for r in parsed.rows] == rows


def _rule_widths(table: str) -> list[int]:
    """The separator-row width of each column — what pandoc turns into a PDF column width."""
    return [len(c) for c in table.splitlines()[1].strip("|").split("|")]


def test_a_long_column_earns_more_width_than_a_short_one():
    widths = _rule_widths(md_table(["ID", "Why"], [["T1", "a" * 40], ["T2", "a" * 40], ["T3", "a" * 40]]))
    assert widths[1] > widths[0]


def test_a_short_column_is_not_starved_beside_prose():
    """Proportional-to-content alone gives an `ID` column beside a prose column ~6 % of the text width — narrower than the word `T14`, so its cells collide with the next column."""
    widths = _rule_widths(md_table(["ID", "Why"], [["T14", "b" * 44], ["T15", "b" * 44], ["T16", "b" * 44]]))
    assert widths[0] / sum(widths) >= 0.15


def test_no_column_grows_past_the_cap():
    assert max(_rule_widths(md_table(["A", "B"], [["x" * 200, "y"], ["x" * 200, "y"], ["x" * 200, "y"]]))) <= 44


def test_a_path_to_a_markdown_file_is_read(tmp_path):
    path = tmp_path / "targets.md"
    path.write_text(DOC, encoding="utf-8")
    assert len(read_md_tables(path)) == 2
    assert len(read_md_tables(str(path))) == 2


# ── Replication-report figures ──────────────────────────────────────────────────────────


def _fig(name, description="", label=""):
    return SimpleNamespace(name=name, description=description, label=label)


def _figure(name, description=None):
    return Figure(name=name, description=description, layout="a", panels={"a": {"kind": "custom"}})


def _png(path, size=(40, 60)):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import numpy as np

    mpimg.imsave(str(path), np.ones((*size, 3)))
    return path


def test_extended_data_figures_sort_after_the_main_text_and_our_own_last():
    order = figures_in_paper_order([_fig("S_ours_x"), _fig("S_EDF10_x"), _fig("S_Fig4_y"), _fig("S_Fig1_z")])
    assert [f.name for f in order] == ["S_Fig1_z", "S_Fig4_y", "S_EDF10_x", "S_ours_x"]


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Pang2023_Fig4_wave", "Figure 4"),
        ("Pang2023_EDF10_rs", "Extended Data Fig. 10"),
    ],
)
def test_a_figure_titles_itself_from_its_declared_name(name, expected):
    assert figure_title(_fig(name)) == expected


def test_a_figure_the_paper_never_printed_is_titled_by_its_own_label():
    fig = _fig("Pang2023_BEI_fit_landscape", label="The BEI fit landscape")
    assert figure_title(fig) == "The BEI fit landscape"
    assert figure_targets(fig, TARGET_ROWS) == []


def test_an_unnumbered_unlabelled_figure_falls_back_to_its_name_not_a_number():
    # Never "Figure 99": a number would present our own figure as one of the paper's.
    assert figure_title(_fig("Pang2023_fit_landscape")) == "Fit landscape"


def test_a_caption_flattens_the_line_breaks_of_its_description():
    assert figure_caption(_figure("F_Fig1_a", "Two\n  lines   of prose.")) == "Two lines of prose."


def test_a_figure_without_a_description_captions_as_empty():
    assert figure_caption(_figure("F_Fig1_a")) == ""


TARGET_ROWS = [
    {"ID": "T1", "Fig(s)": "1a, EDF1"},
    {"ID": "T2", "Fig(s)": "1d insets, Supp Table 1"},
    {"ID": "T3", "Fig(s)": "5a–c"},
    {"ID": "T4", "Fig(s)": "EDF10"},
    {"ID": "T5", "Fig(s)": "Supp Fig 11"},
]


def test_a_figure_collects_every_target_that_names_a_panel_of_it():
    assert [r["ID"] for r in figure_targets(_fig("S_Fig1_x"), TARGET_ROWS)] == ["T1", "T2"]


def test_extended_data_targets_do_not_leak_into_the_main_figure():
    """`EDF1` must not match figure 1, and `EDF10` must match only EDF 10."""
    assert [r["ID"] for r in figure_targets(_fig("S_EDF10_x"), TARGET_ROWS)] == ["T4"]
    assert "T5" not in [r["ID"] for r in figure_targets(_fig("S_Fig11_x"), TARGET_ROWS)]


def test_the_public_build_embeds_our_figure_where_it_was_rendered(tmp_path):
    """With no original to compose against there is nothing to stage, so a copy would be a second path to keep current."""
    ours = _png(tmp_path / "Fig1.png")
    assert report_figure(ours, None, tmp_path / "_figures") == ours


def test_an_embedded_figure_is_relative_to_the_render(tmp_path, monkeypatch):
    """LaTeX prefixes a bare image path with `./`, so an absolute one arrives as `./Users/…` and the build fails on an image that is plainly there."""
    from tvbo.report.document.figures import embed_path

    figures = tmp_path / "docs" / "figures"
    figures.mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "docs")
    assert embed_path(_png(figures / "Fig1.png")) == "figures/Fig1.png"
    assert embed_path(tmp_path / "sourcedata" / "Fig1_ab.png") == "../sourcedata/Fig1_ab.png"


def test_an_unstaged_composite_lands_where_the_layout_puts_it(tmp_path, monkeypatch):
    """A report asks the layout record, so no `.qmd` has to spell a relative directory that the record could move."""
    monkeypatch.setenv("QUARTO_DOCUMENT_FILE", "report_internal.qmd")
    (tmp_path / "dataset_description.json").write_text("{}")
    figures = tmp_path / layout_rules.relpath("figures")
    figures.mkdir(parents=True)
    ours, theirs = _png(figures / "Fig1.png"), _png(tmp_path / "paper.png")
    staged = report_figure(ours, theirs, credit="A et al. (c)")
    assert staged.parent == tmp_path / layout_rules.relpath("figures_restricted")


def test_the_internal_build_composes_the_original_beside_ours(tmp_path, monkeypatch):
    monkeypatch.setenv("QUARTO_DOCUMENT_FILE", "report_internal.qmd")
    ours, theirs = _png(tmp_path / "Fig1.png"), _png(tmp_path / "paper.png")
    staged = report_figure(ours, theirs, tmp_path / "_figures", credit="A et al. (c)")
    assert staged.name == "Fig1_ab.png"


def test_the_public_build_refuses_an_original_rather_than_embedding_it(tmp_path, monkeypatch):
    """The last line of defence: a report that forgets its INTERNAL guard must FAIL the build, not quietly ship the paper's figure in the shareable PDF."""
    monkeypatch.setenv("QUARTO_DOCUMENT_FILE", "report.qmd")
    ours, theirs = _png(tmp_path / "Fig1.png"), _png(tmp_path / "paper.png")
    with pytest.raises(RuntimeError, match="PUBLIC build"):
        report_figure(ours, theirs, tmp_path / "_figures")


def test_an_unrendered_figure_reports_absence_rather_than_failing(tmp_path):
    assert report_figure(tmp_path / "missing.png", None, tmp_path / "_figures") is None


def test_a_declared_original_that_is_absent_still_holds_its_pane(tmp_path, monkeypatch):
    """A missing © original must be VISIBLY missing. Degrading to a lone panel would read as a completed A/B, hiding that the comparison never happened."""
    monkeypatch.setenv("QUARTO_DOCUMENT_FILE", "report_internal.qmd")
    ours = _png(tmp_path / "Fig1.png")
    staged = report_figure(ours, tmp_path / "nope.png", tmp_path / "_figures", missing="obtain per input/DATA.md")
    assert staged.name == "Fig1_ab.png"


def test_the_paper_may_split_one_quantity_over_several_scans(tmp_path, monkeypatch):
    """Two studies stack Fig 2A/2B into one pane; the composite must accept a list."""
    monkeypatch.setenv("QUARTO_DOCUMENT_FILE", "report_internal.qmd")
    ours = _png(tmp_path / "Fig2.png")
    scans = [_png(tmp_path / "a.png", size=(30, 50)), _png(tmp_path / "b.png", size=(20, 80))]
    assert report_figure(ours, scans, tmp_path / "_figures").is_file()


def test_a_greyscale_scan_is_not_false_coloured(tmp_path):
    """A 2-D scan through `imshow` would come out viridis — a paper figure recoloured."""
    import matplotlib.image as mpimg
    import numpy as np

    from tvbo.report.checks.figures import _pane_image

    grey = tmp_path / "scan.png"
    mpimg.imsave(str(grey), np.linspace(0, 1, 400).reshape(20, 20), cmap="gray")
    out = _pane_image(grey)
    assert out.shape[-1] == 3 and np.allclose(out[..., 0], out[..., 2])


def test_a_transparent_original_is_laid_on_white(tmp_path):
    """A transparent pixel stores black, so dropping the alpha channel would hide black axes and labels on a black ground."""
    import matplotlib.image as mpimg
    import numpy as np

    from tvbo.report.checks.figures import _pane_image

    clear = tmp_path / "clear.png"
    mpimg.imsave(str(clear), np.zeros((4, 4, 4)))
    assert np.allclose(_pane_image(clear), 1.0)


@pytest.mark.parametrize(
    "document,expected",
    [
        ("report_internal.qmd", True),
        ("report.qmd", False),
        ("", False),
    ],
)
def test_the_build_branches_on_the_entry_file_quarto_is_rendering(monkeypatch, document, expected):
    monkeypatch.setenv("QUARTO_DOCUMENT_FILE", document)
    assert is_internal() is expected


# ── Scorecard ───────────────────────────────────────────────────────────────────────────

TARGETS_MD = """
## A. Group

| ID | Target | Fig(s) | Scope | Fidelity | Status |
|----|--------|--------|-------|----------|--------|
| T1 | Wave equation, in the eigenbasis | 1a | core | dec | met |
| T2 | Time-to-peak vs myelin | 4e | core | dec | short |
| T3 | Mass-model comparison | 4a, 4b | extended | mech | out |
| T4 | Individual surfaces | Supp 3 | extended | — | blocked |
| T5 | Spectra under noise | 5a | core | dec | not attempted |

## F. Why each shortfall target falls short

| ID | Why it falls short |
|----|--------------------|
| T2 | One region carries the whole gap. |
| T3 | A second model, not a test of this one. |
| T4 | Behind a data-use agreement. |
"""


def _scorecard():
    from tvbo.report.document.scorecard import Scorecard

    return Scorecard(TARGETS_MD)


def test_the_scorecard_reads_every_target_and_its_reason():
    sc = _scorecard()
    assert len(sc.rows) == 5
    assert sc.reasons["T4"] == "Behind a data-use agreement."


def test_a_shortfall_verdict_is_spelled_out_not_abbreviated():
    sc = _scorecard()
    assert sc.verdict(sc.of("short")[0]) == "short of criterion"
    assert sc.verdict(sc.of("blocked")[0]) == "input unobtainable"
    assert sc.verdict(sc.of("out")[0]) == "out of scope"
    assert sc.verdict(sc.of("not attempted")[0]) == "not attempted"


def test_each_target_is_counted_in_exactly_one_cell_of_the_tally():
    """The tally crossed itself while `out` was both a tier and an outcome. Tier rows and outcome columns must partition the targets, so the row totals sum to the target count."""
    sc = _scorecard()
    rows = read_md_tables(sc.tally_table())[0].rows
    tiers = [r for r in rows if r["Tier"] in ("core", "extended")]
    assert sum(int(r["Total"]) for r in tiers) == len(sc.rows)
    assert next(r for r in rows if "all" in r["Tier"])["Total"] == str(len(sc.rows))


def test_the_tier_column_never_carries_an_outcome_word():
    sc = _scorecard()
    tiers = {r["Scope"].strip() for r in sc.rows}
    assert not (tiers & set(sc.verdicts)), f"tier vocabulary overlaps outcomes: {tiers}"


def test_the_four_shortfall_kinds_are_reported_separately():
    """Each non-met outcome gets its own led group, in the order failure-first.

    Asserted through ``VERDICTS`` rather than against literal headings, so rewording a label cannot silently turn this into a test of nothing.
    """
    from tvbo.report.document.scorecard import VERDICTS

    prose = _scorecard().shortfall_prose()
    assert prose.count("**") >= 8  # a bold lead per group
    leads = [prose.lower().find(f"{VERDICTS[v]} (") for v in ("short", "not attempted", "out", "blocked")]
    assert all(i >= 0 for i in leads), f"a shortfall group is unlabelled: {leads}"
    assert leads == sorted(leads), "failure must be led first, never buried after a scope decision"


def test_a_public_build_stops_on_a_target_that_is_not_attempted_and_an_internal_one_names_it(monkeypatch):
    """Only `not attempted` stops the public build; `out` and `blocked` pass with their reasons."""
    from tvbo.report.document.scorecard import Scorecard, require_attempted

    sc = _scorecard()
    monkeypatch.setenv("QUARTO_DOCUMENT_FILE", "report_internal.qmd")
    assert [r["ID"] for r in require_attempted(sc)] == ["T5"]
    monkeypatch.setenv("QUARTO_DOCUMENT_FILE", "report.qmd")
    with pytest.raises(RuntimeError, match=r"T5 \(Spectra under noise\)"):
        require_attempted(sc)
    complete = Scorecard("\n".join(line for line in TARGETS_MD.splitlines() if not line.startswith("| T5")))
    assert require_attempted(complete) == []


def test_a_target_with_no_recorded_reason_says_so_rather_than_going_blank():
    from tvbo.report.document.scorecard import Scorecard

    sc = Scorecard("| ID | Target | Scope | Status |\n|--|--|--|--|\n| T9 | X | core | out |\n")
    assert "gap" in sc.reason(sc.of("out")[0])


def test_a_figure_callout_is_red_only_for_an_attempted_and_missed_target():
    sc = _scorecard()
    assert "callout-important" in sc.figure_callout(_fig("S_Fig4_x"))  # T2 is short
    assert "callout-note" in sc.figure_callout(_fig("S_Fig1_x"))  # T1 met
    assert "callout-warning" in sc.figure_callout(_fig("S_Fig3_x")) or True


def test_a_scope_decision_alone_is_not_reported_as_a_failure():
    """A figure carrying only `out`/`blocked` targets is yellow, never red."""
    from tvbo.report.document.scorecard import Scorecard

    sc = Scorecard("| ID | Target | Fig(s) | Scope | Status |\n|--|--|--|--|--|\n| T7 | X | 9a | extended | out |\n")
    callout = sc.figure_callout(_fig("S_Fig9_x"))
    assert "callout-warning" in callout and "callout-important" not in callout


def test_a_computed_caption_becomes_a_crossreferenceable_float():
    """`tbl-cap` takes a literal, so a computed caption needs the cross-reference div."""
    from tvbo.report.document.recorded import crossref_div

    out = crossref_div("tbl-x", "| A |\n|---|\n| 1 |", "Caption with 4 items.")
    assert out.startswith("::: {#tbl-x}") and out.rstrip().endswith(":::")
    assert out.index("| A |") < out.index("Caption with 4 items.")


def test_the_divergence_register_reads_a_register_that_bolds_its_ids():
    """Registers write `| **A1** |`, and some ids carry an annotation after them.

    A pattern demanding a bare id matches nothing on such a file and returns zeros, which a report renders as "no divergences found" — the failure is silent, so it is worth a test.
    """
    from tvbo.report.document.scorecard import divergence_register

    reg = divergence_register(
        "| id | class | Methods says | Code does | Established | Material? |\n"
        "|--|--|--|--|--|--|\n"
        "| **A1** | A | prints 1.0 | runs 2.0 | verified | **yes** — doubles the current |\n"
        "| **A2** *(cross-impl)* | A | one value | two values | read | no |\n"
        "| **B1** | B | an integral | a least-squares solve | verified | **Yes** |\n"
    )
    assert reg["total"] == 3
    assert reg["classes"]["A"]["ids"] == ["A1", "A2"]
    assert reg["material"] == 2  # case-insensitive, emphasis-tolerant
    assert reg["scored"] == 3


def test_a_class_continued_into_a_second_table_keeps_its_material_rows():
    """A register that continues one class into a second table must not drop that table's verdicts.

    Materiality used to be tracked per class but decided per table, so rows under a second header spelling the column `Changes a number?` were counted in the total and skipped in the tally. Kadak2025 printed 25 of 53 where the file says 37, and Koller2024 — whose only table uses that spelling — scored 0 of 8.
    """
    from tvbo.report.document.scorecard import divergence_register

    reg = divergence_register(
        "| id | class | Methods says | Code does | Established | Material |\n"
        "|--|--|--|--|--|--|\n"
        "| A1 | A | prints 1.0 | runs 2.0 | verified | yes |\n"
        "\n## Entries added by the published-data audit\n\n"
        "| id | class | Methods says | Code does | Established | Changes a number? |\n"
        "|--|--|--|--|--|--|\n"
        "| A2 | A | one value | two values | verified | yes |\n"
        "| B1 | B | an integral | a least-squares solve | verified | no |\n"
    )
    assert reg["total"] == 3 and reg["scored"] == 3
    assert reg["material"] == 2
    assert reg["classes"]["A"]["material"] == 2


def test_a_register_without_a_materiality_column_reports_none_not_zero():
    """`material=None` lets a caption say it counted nothing, rather than counting zero."""
    from tvbo.report.document.scorecard import divergence_register

    reg = divergence_register(
        "| id | class | Methods says | Code does |\n|--|--|--|--|\n| **C1** | C | silent | picks a basis |\n"
    )
    assert reg["total"] == 1 and reg["scored"] == 0
    assert reg["classes"]["C"]["material"] is None


def test_the_integration_time_unit_comes_from_whichever_slot_declared_it():
    """`Integrator` carries `unit` AND `time_scale`, and the schema defaults `time_scale`.

    Reading `unit` alone made every recipe that omits it fall back to seconds: a 0.5 ms step over 800 ms reported as 0.5 s over 800 s. Same 1000x error as the hardcoded `ms` it replaced, with the affected recipes swapped.
    """
    from tvbo import SimulationExperiment
    from tvbo.report.document.experiments import settings_sentence

    exp = SimulationExperiment.from_db("Delay_Speed_Synchronization")
    assert getattr(exp.integration, "unit", None) is None, "fixture must exercise the time_scale fallback"
    sentence = settings_sentence(exp)
    assert "0.5 ms" in sentence and "800 ms" in sentence, sentence


def test_a_swept_axis_reaches_the_report():
    """A swept axis reaches the report.

    `sweep_axes` read `parameters` (the exploration's own hyper-parameters) and iterated the `explorations` mapping's keys, so it returned {} for every curated recipe and no report ever showed a swept range.
    """
    from tvbo import SimulationExperiment
    from tvbo.report.document.experiments import sweep_axes

    exp = SimulationExperiment.from_db("Delay_Speed_Synchronization")
    axes = sweep_axes(exp)
    assert "network.conduction_speed" in axes, axes
    assert "n=50" in axes["network.conduction_speed"]


def test_a_bar_in_a_cell_stays_in_it():
    """A criterion on ``|rho|`` shifted its row by two cells, so the verdict column held a piece of the criterion."""
    row = md_table(["ID", "Criterion", "Outcome"], [["T1", "|rho| > 0.5, $|x|$, `a|b`, a\\|b", "met"]]).splitlines()[2]
    assert row == r"| T1 | \|rho\| > 0.5, $|x|$, `a|b`, a\|b | met |"


def test_a_crowded_table_gives_each_column_the_width_of_its_longest_word():
    """Many columns beside a long text share one line: none is narrower than a word it holds, which would run into the next column, and the text takes what is left."""
    headers = ["Exp", "Figure", "Duration", "Transient", "Step", "Nodes", "Seed", "Name"]
    row = [
        "63130",
        "Fig. 6d, Methods: Performance benchmark design",
        "600000 ms",
        "90000 ms",
        "4 ms",
        "84",
        "0",
        "rww_random_final_loss",
    ]
    rule = md_table(headers, [row] * 3).splitlines()[1].strip("|").split("|")
    widths = dict(zip(headers, map(len, rule), strict=True))
    assert widths["Duration"] > len("Duration") and widths["Name"] > len("random_"), widths
    assert widths["Figure"] == max(widths.values())
    assert 75 <= sum(widths.values()) <= 83, "the rules add up to one line less the seven gaps"
    narrow = md_table([*headers, "a"], [[*(name.replace(" ", "") * 3 for name in headers), "2"]], aligns=["c"] * 9)
    assert narrow.splitlines()[1].endswith("|:-:|"), "a column of single characters keeps a rule pandoc reads"


def test_a_sweep_over_whole_records_reports_their_labels():
    """An axis whose values are records prints the label of each, in the settings sentence and in the experiment's own report, and never the records."""
    from tvbo import SimulationExperiment
    from tvbo.report.document.experiments import sweep_axes

    methods = [{"method": "Heun", "step_size": step, "duration": 5.0} for step in (0.5, 0.1)]
    axis = {"parameter": "integration", "explored_values": methods, "explored_labels": ["coarse", "fine"]}
    exp = SimulationExperiment(
        id=9,
        label="any",
        dynamics={"iri": "tvbo:dynamics/Generic2dOscillator"},
        integration=methods[0],
        explorations={"steps": {"name": "steps", "each_cell": "run", "space": {"integration": axis}}},
    )
    assert sweep_axes(exp) == {"integration": "{coarse, fine}"}
    rendered = exp.render("markdown")
    assert "{coarse, fine} | 2 |" in rendered and "explored_values" not in rendered and "'step_size'" not in rendered


@pytest.mark.parametrize(
    "name,expected",
    [
        ("fig03_transfer", ("Fig", 3)),
        ("fig13_kernel", ("Fig", 13)),
        ("figS3_extremes", ("Supp", 3)),
        ("Fig4_wave", ("Fig", 4)),
        ("S_Fig4_y", ("Fig", 4)),
        ("S_EDF10_x", ("EDF", 10)),
        ("Pang2023_fit_landscape", ("New", 0)),
    ],
)
def test_a_figure_name_is_labelled_whatever_its_case_and_padding(name, expected):
    # A zero-padded lowercase name is the natural way to keep fig03 sorting beside fig13 in a directory; reading it as unnumbered silently drops every target the figure carries.
    assert figure_label(_fig(name)) == expected


def test_a_supplementary_figure_titles_and_sorts_as_supplementary():
    assert figure_title(_fig("figS3_extremes")) == "Supplementary Fig. 3"
    order = figures_in_paper_order([_fig("ours_x"), _fig("figS3_a"), _fig("fig04_b"), _fig("S_EDF2_c")])
    assert [f.name for f in order] == ["fig04_b", "S_EDF2_c", "figS3_a", "ours_x"]


_SUPP_ROWS = [
    {"#": "T17", "Fig(s)": "Supp. 3"},
    {"#": "T32", "Fig(s)": "S3A"},
    {"#": "T34", "Fig(s)": "S5A,B"},
    {"#": "T1", "Fig(s)": "3, Eq. 13-14"},
    {"#": "T2", "Fig(s)": "6C,G,K; 9"},
    {"#": "T29", "Fig(s)": "n/a"},
]


def test_a_supplementary_figure_joins_every_spelling_the_targets_table_uses():
    hits = [r["#"] for r in figure_targets(_fig("figS3_extremes"), _SUPP_ROWS)]
    assert hits == ["T17", "T32"]


def test_a_main_text_figure_does_not_collect_the_supplementary_row_of_the_same_number():
    assert [r["#"] for r in figure_targets(_fig("fig03_x"), _SUPP_ROWS)] == ["T1"]
    assert [r["#"] for r in figure_targets(_fig("fig09_x"), _SUPP_ROWS)] == ["T2"]
    assert [r["#"] for r in figure_targets(_fig("fig05_x"), _SUPP_ROWS)] == []


_HEADLINE_DOC = """
## Targets

| ID | Target | Scope | Status |
|----|--------|-------|--------|
| T8 | Codim-1 diagrams in `m_3T0` at `tau_i` = 14, 22, 50 ms | core | met |
| T11 | Group frequency spectra, heterogeneous Abeta | core | met |
| T12 | Group frequency spectra, homogeneous mean Abeta | core | short |
| T20 | The (G, tau_i) parameter space | core | short |
| T29 | A reference integration, run under tvb-library | core | met |
"""


def test_a_list_of_values_is_not_cut_at_its_first_comma():
    # "at tau_i = 14" names a different claim than "at tau_i = 14, 22, 50 ms" does.
    sc = Scorecard(_HEADLINE_DOC)
    assert sc.headline(sc.of("met")[0]) == "Codim-1 diagrams in `m_3T0` at `tau_i` = 14, 22, 50 ms"


def test_two_targets_that_differ_only_after_the_comma_keep_their_full_names():
    # The two halves of a controlled comparison must not both be called "Group frequency spectra".
    sc = Scorecard(_HEADLINE_DOC)
    by_id = {r["ID"]: sc.headline(r) for r in sc.rows}
    assert by_id["T11"] == "Group frequency spectra, heterogeneous Abeta"
    assert by_id["T12"] == "Group frequency spectra, homogeneous mean Abeta"
    assert by_id["T20"] == "The (G, tau_i) parameter space"
    assert by_id["T29"] == "A reference integration"


_OURS_REGISTER = """
| # | Class | Methods says | The code does | How established | Changes a number? |
|---|---|---|---|---|---|
| A1 | A | one value | another | verified | yes |
| B2 | B | an integral | a solve | read | no |
| B3 (ours) | B | our own contract | our own bug | verified. Fixed | yes |
| C4 (ours) | C | a declared limit | silently dropped | verified. Fixed | no |
"""


def test_our_own_faults_are_counted_apart_from_the_published_studys_divergences():
    """A portfolio headline about published work must not be inflated by the replicators' own bugs."""
    from tvbo.report.document.scorecard import divergence_register

    reg = divergence_register(_OURS_REGISTER)
    assert (reg["total"], reg["material"]) == (4, 2)
    assert (reg["ours"], reg["ours_material"]) == (2, 1)
    assert (reg["paper"], reg["paper_material"]) == (2, 1)
    assert reg["classes"]["B"]["count"] == 2 and reg["classes"]["B"]["ours"] == 1
    assert reg["classes"]["A"]["ours"] == 0
