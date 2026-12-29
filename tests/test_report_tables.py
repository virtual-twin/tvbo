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
    SimpleNamespace(id="T1", figures=["1a", "EDF1"]),
    SimpleNamespace(id="T2", figures=["1d insets", "Supp Table 1"]),
    SimpleNamespace(id="T3", figures=["5a–c"]),
    SimpleNamespace(id="T4", figures=["EDF10"]),
    SimpleNamespace(id="T5", figures=["Supp Fig 11"]),
]


def test_a_figure_collects_every_target_that_names_a_panel_of_it():
    assert [r.id for r in figure_targets(_fig("S_Fig1_x"), TARGET_ROWS)] == ["T1", "T2"]


def test_extended_data_targets_do_not_leak_into_the_main_figure():
    """`EDF1` must not match figure 1, and `EDF10` must match only EDF 10."""
    assert [r.id for r in figure_targets(_fig("S_EDF10_x"), TARGET_ROWS)] == ["T4"]
    assert "T5" not in [r.id for r in figure_targets(_fig("S_Fig11_x"), TARGET_ROWS)]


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


def test_a_computed_caption_becomes_a_crossreferenceable_float():
    """`tbl-cap` takes a literal, so a computed caption needs the cross-reference div."""
    from tvbo.report.document.recorded import crossref_div

    out = crossref_div("tbl-x", "| A |\n|---|\n| 1 |", "Caption with 4 items.")
    assert out.startswith("::: {#tbl-x}") and out.rstrip().endswith(":::")
    assert out.index("| A |") < out.index("Caption with 4 items.")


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
    SimpleNamespace(id="T17", figures=["Supp. 3"]),
    SimpleNamespace(id="T32", figures=["S3A"]),
    SimpleNamespace(id="T34", figures=["S5A", "B"]),
    SimpleNamespace(id="T1", figures=["3", "Eq. 13-14"]),
    SimpleNamespace(id="T2", figures=["6C", "G", "K", "9"]),
    SimpleNamespace(id="T29", figures=["n/a"]),
]


def test_a_supplementary_figure_joins_every_spelling_the_targets_table_uses():
    hits = [r.id for r in figure_targets(_fig("figS3_extremes"), _SUPP_ROWS)]
    assert hits == ["T17", "T32"]


def test_a_main_text_figure_does_not_collect_the_supplementary_row_of_the_same_number():
    assert [r.id for r in figure_targets(_fig("fig03_x"), _SUPP_ROWS)] == ["T1"]
    assert [r.id for r in figure_targets(_fig("fig09_x"), _SUPP_ROWS)] == ["T2"]
    assert [r.id for r in figure_targets(_fig("fig05_x"), _SUPP_ROWS)] == []


def test_a_sweep_over_a_parameter_of_two_inputs_is_told_once_and_in_words():
    """Two inputs swept side by side over one delay give one clause, which names the delay by its description, since no table of the model holds it."""
    from tvbo import SimulationExperiment
    from tvbo.report.document import experiments

    delay = {"onset": {"value": 0.0, "description": "Onset of the pulse"}}
    pulse = {
        "event_type": "continuous",
        "condition": {"rhs": "V"},
        "condition_states": ["V"],
        "affect": {"rhs": "tau - onset"},
        "parameters": delay,
    }
    exp = SimulationExperiment(
        id=9,
        label="any",
        dynamics={"iri": "tvbo:models/Generic2dOscillator"},
        events={"s1": pulse, "s2": pulse},
        integration={"method": "Heun", "step_size": 0.5, "duration": 5.0},
        explorations={
            "onsets": {"mode": "zip", "space": {f"{s}.onset": {"explored_values": [1.0, 2.0]} for s in ("s1", "s2")}}
        },
    )
    assert experiments._setting_clauses(exp)["sweep"] == "sweeping the onset of the pulse over {1, 2}"


@pytest.mark.backend_core
@pytest.mark.parametrize(
    ("path", "told"),
    [
        ("algorithms.fic.execution.random_seed", "the random seed"),
        ("dynamics.parameters.receptor.used.output", r"the source of $\mathrm{receptor}$"),
        ("dynamics.parameters.receptor.used.sel.draw", r"the draw of $\mathrm{receptor}$"),
    ],
)
def test_a_swept_slot_of_a_record_is_told_in_words(path, told):
    from tvbo.report.document import experiments
    from tvbo.specify.datamodel import SimulationExperiment

    assert experiments._swept_text(SimulationExperiment(id=1), path) == told


def test_a_distribution_is_told_with_its_parameters():
    """A normal distribution without its mean and spread would not say what was drawn."""
    from tvbo.report import document as report
    from tvbo.specify.datamodel import Distribution

    drawn = Distribution(name="Gaussian", axis="time", parameters={"mean": {"value": 0.0}, "std": {"value": 2.0}})
    assert report.distribution_text(drawn) == "Gaussian mean=0 std=2 along time"


def test_a_link_takes_the_width_of_its_text():
    linked, plain = (
        md_table(["", "Claim"], [[cell, "a claim of several words"]]) for cell in ("[T1](#sec-t1-of-the-report)", "T1")
    )
    assert linked.splitlines()[1] == plain.splitlines()[1]


def test_a_cell_of_several_paragraphs_stays_one_row():
    table = md_table(["Quantity", "Text"], [["Mean", "First line.\n\n  Second paragraph."], ["Rate", "Other."]])
    assert "| Mean | First line. Second paragraph. |" in table and len(table.splitlines()) == 4


@pytest.mark.backend_core
@pytest.mark.parametrize(
    ("unit", "latex"),
    [
        ("s_per_ms", r"\frac{\mathrm{s}}{\mathrm{ms}}"),
        ("per_mm2", r"\mathrm{mm}^{-2}"),
        ("uF_per_cm2", r"\frac{\mu\mathrm{F}}{\mathrm{cm}^{2}}"),
        ("per_sqrt_ms", r"\mathrm{ms}^{-1/2}"),
        ("kohm_cm", r"\mathrm{k}\Omega\,\mathrm{cm}"),
        ("percent", r"\%"),
        ("dimensionless", ""),
        ("mV/ms", r"\mathrm{mV/ms}"),
    ],
)
def test_a_unit_put_together_from_others_is_their_fraction(unit, latex):
    from tvbo.specify.units.spellings import unit_to_latex

    assert unit_to_latex(unit) == latex


@pytest.mark.backend_core
def test_an_event_states_every_effect_and_what_it_sets():
    from tvbo.report import document as report
    from tvbo.specify.datamodel import Event

    events = {
        "spike_in": Event(name="spike_in", affect={"rhs": "u = u + U; v = v + u*x"}),
        "train": Event(name="train", event_type="preset_time", trigger_times=[40, 80]),
    }
    text = report.event_table(events)
    assert r"$u \leftarrow u + U$, $v \leftarrow v + u x$" in text or r"$u \leftarrow U + u$, $v \leftarrow v + u x$" in text
    assert "at 40, 80" in text


@pytest.mark.backend_core
def test_networks_of_cells_state_their_populations_and_connections():
    from types import SimpleNamespace as Record

    from tvbo.report import document as report
    from tvbo.specify.datamodel import Edge, Node

    def network(weight):
        edge = {"dynamics": "Syn", "connectivity": "all_to_all", "parameters": {"weight": {"value": weight}}}
        nodes = [Node(id=1, label="E", dynamics="Cell", size=80), Node(id=2, dynamics="Cell", size=20)]
        return Record(nodes=nodes, edges=[Edge(source=1, target=2, **edge), Edge(source=2, target=1, **edge)])

    experiments = [Record(id=i, network=network(w)) for i, w in ((1, 0.5), (2, 0.5), (3, 0.7))]
    (first, populations, connections), (second, *_) = report.cell_networks(experiments)
    assert (first, second) == ("1 and 2", "3")
    assert "| E (1) | Cell | 80 |" in populations and "| 1 to 2; 2 to 1 | Syn | all to all | 0.5 |" in connections
    assert report.cell_networks([Record(id=4, network=Record(nodes=[Node(id=1), Node(id=2)], edges=[]))]) == []


@pytest.mark.backend_core
def test_swept_values_keep_the_decimals_that_tell_them_apart():
    from types import SimpleNamespace

    from tvbo.report import document as report

    assert report.range_text(SimpleNamespace(explored_values=[-1.76128, -1.76131])) == "{-1.76128, -1.76131}"


@pytest.mark.backend_core
def test_a_component_and_a_model_that_share_states_are_two_systems():
    from types import SimpleNamespace

    from tvbo.report import document as report
    from tvbo.specify.datamodel import Dynamics

    def experiment(name, iri=None):
        states = {s: {"equation": {"rhs": f"-{s}"}} for s in ("u", "x")}
        return SimpleNamespace(id=name, dynamics=Dynamics(name=name, iri=iri, state_variables=states), network=None)

    synapse, rate = experiment("Synapse", "extends:baseSynapse"), experiment("Rate")
    assert [f.label for f in report.model_families([synapse, rate])] == ["Synapse", "Rate"]
    assert [f.label for f in report.model_families([experiment("First"), rate])] == ["First"]


def test_a_spatial_model_is_described_by_the_solver_that_steps_it():
    """The run of a spatial model reads the solver of `field_dynamics` alone, so the default method and step of `integration` are not told of it."""
    from tvbo import SimulationExperiment
    from tvbo.report.document.experiments import experiment_facts, settings_sentence

    solver = {"method": "crank-nicolson", "step_size": 0.0001}
    exp = SimulationExperiment.from_dict(
        {"id": 1, "field_dynamics": {"solver": solver}, "integration": {"duration": 0.1, "time_scale": "s"}}
    )
    assert "crank-nicolson" in settings_sentence(exp) and "Heun" not in settings_sentence(exp)
    assert experiment_facts(exp)["Method"] == "crank-nicolson"


def test_couplings_that_give_one_parameter_different_values_are_each_told():
    """Two couplings may each declare a gain `G`; the settings of the experiment state both, by coupling."""
    from types import SimpleNamespace

    from tvbo.report.document.experiments import _coupling_clause

    coupling = {
        name: {"name": name, "parameters": {"G": {"name": "G", "value": g}}} for name, g in (("near", 1.0), ("far", 5.0))
    }
    experiment = SimpleNamespace(dynamics=None, network=None, coupling=coupling)
    assert _coupling_clause(experiment, {}) == "$G$ = 1 in the coupling `near`, $G$ = 5 in the coupling `far`"
