"""`SimulationStudy.report` writes each shared thing once.

A per-experiment Methods section repeats the model for every experiment that uses it:
Jansen1995's seven experiments emitted 1209 lines and about thirty tables, of which the six state equations, the symbol table and the parameter table were the same text over and over. These tests pin the contract that removes that — one system per family, deltas for variants, one comparison table carrying only what differs — and the two properties a generated cross-referenced document breaks silently without: unique anchors, and no number left to drift.
"""

import re
from types import SimpleNamespace

import pytest

from tvbo import Network, SimulationExperiment, SimulationStudy
from tvbo.specify.records import slot_of

RECIPE = """
title: A study whose experiments share one model
label: Mini
key: Mini2020
experiments:
  - id: 1
    label: baseline
    description: Establishes the resting decay.
    references: ["Fig. 1"]
    observations: &observations
      rate:
        label: Mean deflection
        source: x
        aggregation: mean
        time_scale: s
        description: Averaged over the post-transient window.
      spectrum:
        label: Power spectrum
        source: x
        window_size: 100
        time_scale: s
    dynamics: &base
      name: Decay
      label: Linear decay
      state_variables:
        x:
          equation: {rhs: "-k * x"}
          unit: mV
          description: membrane deflection
      parameters:
        k: {value: 2.0, unit: 1/s, description: decay rate}
        drive: {value: 0.0, description: constant drive}
    integration: &integration
      method: RungeKutta4thOrder
      duration: 1.0
      step_size: 0.001
      transient_time: 0.1
      unit: s
  - id: 2
    label: repeat
    description: The same model again, to be collapsed onto the first.
    references: ["Fig. 2"]
    observations: *observations
    dynamics: *base
    integration: *integration
    network:
      number_of_nodes: 2
      coupling:
        c_net:
          label: Linear diffusive coupling
          delayed: false
          incoming_states: [x]
          local_states: [x]
          pre_expression: {rhs: "x_j - x_i"}
          post_expression: {rhs: "gx"}
  - id: 3
    label: driven
    description: Adds a constant drive.
    part: supplementary
    references: ["Fig. 3"]
    dynamics:
      <<: *base
      name: DecayDriven
      label: Linear decay with drive
      state_variables:
        x:
          equation: {rhs: "-k * x + drive"}
          unit: mV
          description: membrane deflection
      parameters:
        k: {value: 2.0, unit: 1/s, description: decay rate}
        drive: {value: 1.5, description: constant drive}
    integration:
      <<: *integration
      duration: 4.0
  - id: 4
    label: observed
    description: The base model with a haemodynamic readout bolted on.
    references: ["Fig. 4"]
    dynamics:
      <<: *base
      name: DecayObserved
      label: Linear decay with a readout
      state_variables:
        x:
          equation: {rhs: "-k * x"}
          unit: mV
          description: membrane deflection
        h:
          equation: {rhs: "x - h"}
          description: readout filter
      parameters:
        k: {value: 2.0, unit: 1/s, description: decay rate}
        drive: {value: 0.0, description: constant drive}
    integration: *integration
  - id: 5
    label: unrelated
    description: A different system that happens to share the readout variable.
    references: ["Fig. 5"]
    dynamics:
      name: Oscillator
      label: Harmonic oscillator with the same readout
      state_variables:
        theta:
          equation: {rhs: "omega"}
          description: phase
        h:
          equation: {rhs: "theta - h"}
          description: readout filter
      parameters:
        omega: {value: 1.0, unit: 1/s, description: angular frequency}
    integration: *integration
"""


_BLOCK = re.compile(r"\$\$(.+?)\$\$(\s*\{#(eq-[a-z0-9-]+)\})?", re.S)


def _unnumbered(text):
    r"""Display equations in *text* carrying neither a Quarto anchor nor a ``\\tag``.

    Matched by capturing the optional anchor, never by a negative lookahead: `$$.+?$$` followed by `(?!...)` backtracks *past the closing delimiter* to satisfy the lookahead, so it silently reports whatever makes the assertion pass. The first version of this check did exactly that and could not fail.
    """
    return [" ".join(m.group(1).split())[:60] for m in _BLOCK.finditer(text) if not m.group(3) and "\\tag{" not in m.group(1)]


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    path = tmp_path_factory.mktemp("study") / "Mini.yaml"
    path.write_text(RECIPE)
    return SimulationStudy.from_file(str(path))


def test_a_shared_model_is_written_once(study):
    """Experiments 1 and 2 declare the same model, so it appears once, not twice."""
    report = study.report("qmd", part="all")
    assert report.count(r"\dot{x}") == 2, "one base equation plus the variant's redefinition"
    assert report.count("| $k$ |") == 1, "the parameter table is not repeated per experiment"


def test_a_variant_contributes_only_its_delta(study):
    """The driven model redefines one equation; nothing else of it is reprinted."""
    report = study.report("qmd", part="all")
    changes = report.split("*Model.* Linear decay (@sec-model-decay) with ")
    assert "drive" in changes[1].split("## ")[0]


def test_sharing_an_auxiliary_variable_does_not_merge_two_systems(study):
    """A shared readout variable is not evidence of a shared model.

    Membership is subset-or-superset of the family's first model, never bare overlap.
    Overlap merged Pang2023's wave field with its BEI mass model because both carry the four Balloon-Windkessel haemodynamic variables, and the report then presented a mass model the paper never published as a *variant* of the wave field.
    """
    from tvbo.report.document.models import model_families

    exps = [study.get_experiment(i) for i in study.experiment_ids()]
    families = model_families(exps)
    assert len(families) == 2, [str(f.label) for f in families]
    decay, oscillator = families
    assert {e.id for e in decay.experiments} == {1, 2, 3, 4}
    assert {e.id for e in oscillator.experiments} == {5}


def test_a_superset_of_the_state_stays_in_the_family(study):
    """Adding a state variable extends a model; it does not make a new one."""
    from tvbo.report.document.models import model_families

    exps = [study.get_experiment(i) for i in study.experiment_ids()]
    decay = model_families(exps)[0]
    labels = [str(slot_of(m.model, "label", "")) for m in decay.models]
    assert "Linear decay with a readout" in labels, labels


def test_every_emitted_table_is_captioned(study):
    """An uncaptioned table still steps LaTeX's table counter, so it shifts every number.

    Pang2023's events table was the one left bare, and it pushed the report's first captioned table to "Table 2" — the reader sees a document whose tables start at two, and the float they cannot see is the one that took the number.
    """
    import re

    report = study.report("qmd", part="all")
    lines = report.splitlines()
    tables = sum(1 for i, line in enumerate(lines) if line.startswith("|") and (i == 0 or not lines[i - 1].startswith("|")))
    captions = len(re.findall(r"^: .*\{#tbl-[a-z0-9-]+\}", report, re.M))
    assert tables == captions, f"{tables} tables but {captions} captions"


def test_every_anchor_is_unique(study):
    """A duplicate anchor makes every reference to it ambiguous, and Quarto is silent."""
    import re

    anchors = re.findall(r"\{#((?:eq|tbl)-[a-z0-9-]+)\}", study.report("qmd", part="all"))
    assert anchors, "the qmd format must emit anchors"
    assert len(anchors) == len(set(anchors)), f"duplicate anchors: {anchors}"


def test_part_selects_which_experiments_get_a_paragraph_and_a_row(study):
    """`part` moves an experiment's prose and its row in the comparison table; `all` keeps every row."""
    main, supplementary = study.report("qmd"), study.report("qmd", part="supplementary")
    assert "Adds a constant drive." not in main
    assert "Adds a constant drive." in supplementary
    assert "Establishes the resting decay." in main
    assert "| 3 |" not in main and "| 1 |" not in supplementary
    assert "| 1 |" in main and "| 3 |" in study.report("qmd", part="all")


_SUPPLEMENTARY_ONLY = """
  - id: 6
    label: logistic
    description: A growth model only a supplementary experiment uses.
    part: supplementary
    dynamics:
      name: Logistic
      label: Logistic growth
      state_variables:
        y:
          equation: {rhs: "r * y * (1 - y)"}
          description: population
      parameters:
        r: {value: 0.5, unit: 1/s, description: growth rate}
    integration:
      method: RungeKutta4thOrder
      duration: 1.0
      step_size: 0.001
      unit: s
"""


def test_the_two_parts_of_one_document_carry_each_model_and_anchor_once(tmp_path):
    """The supplementary part renders in full only the model no main experiment uses, refers to the main section for the shared one, and no identifier appears in both parts."""
    path = tmp_path / "Mini.yaml"
    path.write_text(RECIPE + _SUPPLEMENTARY_ONLY)
    study = SimulationStudy.from_file(str(path))
    main, supplementary = study.report("qmd"), study.report("qmd", part="supplementary")
    identifiers = re.findall(r"\{#([A-Za-z0-9_-]+)\}", main + supplementary)
    assert identifiers and len(identifiers) == len(set(identifiers)), sorted(
        i for i in identifiers if identifiers.count(i) > 1
    )
    assert "{#sec-model-decay}" in main and "{#sec-model-decay}" not in supplementary
    assert "*Model.* Linear decay (@sec-model-decay)" in supplementary
    assert "{#sec-model-logistic}" in supplementary and "{#eq-logistic-y}" in supplementary
    assert "Logistic growth" not in main


def test_the_comparison_table_carries_only_what_varies(study):
    """Duration differs across the three; the solver and step size do not."""
    report = study.report("qmd", part="all")
    table = report.split("The experiments compared")[0].rsplit("| Exp |", 1)[-1]
    assert "Duration" in table
    assert "Method" not in table and "Delta t" not in table


def test_time_carries_the_integrator_unit(study):
    """The integration block used to hardcode ms, reporting a 1 s run as 1 ms."""
    assert "1 s" in study.report("qmd") and "1 ms" not in study.report("qmd")


def test_markdown_numbers_equations_where_it_cannot_anchor(study):
    r"""Plain markdown has no anchor syntax, so numbering falls back to \\tag."""
    report = study.report("markdown", part="all")
    assert r"\tag{1}" in report and "{#eq-" not in report


def test_every_display_equation_carries_a_number(study):
    """One unnumbered equation is one the prose cannot cite, and nothing flags it.

    The coupling equation was rendered by the coupling's own template, which had no access to the report's numbering — so across ten studies every state equation was numbered and the eleven equations joining the nodes into a network were not.
    """
    for fmt in ("qmd", "markdown"):
        bare = _unnumbered(study.report(fmt, part="all"))
        assert not bare, f"{fmt}: unnumbered {bare}"


def test_the_coupling_equation_is_numbered_with_the_rest(study):
    """The bug this pins: the coupling rendered through its own template, which had no access to the report's numbering, so it emitted bare `$$`."""
    from tvbo.report.document.equations import Equations
    from tvbo.report.document.models import coupling_prose

    exps = [study.get_experiment(i) for i in study.experiment_ids()]
    assert _unnumbered(coupling_prose(exps)), "fixture must exercise the coupling path"
    assert not _unnumbered(coupling_prose(exps, Equations("semantic", "qmd")))


def test_a_declared_state_variable_always_renders_its_equation(study):
    """A state variable whose equation never renders leaves a hole nothing reports.

    Heterogeneous networks declare their models as plain datamodel objects, which lack the symbolic machinery; treating that as "no equations" gave Mongillo2008's twenty-nine experiments a Methods section with no mathematics at all.
    """
    from tvbo.report.document.equations import model_equations
    from tvbo.report.document.models import model_families
    from tvbo.report.document.values import name_items

    exps = [study.get_experiment(i) for i in study.experiment_ids()]
    for family in model_families(exps):
        for entry in family.models:
            declared = set(dict(name_items(slot_of(entry.model, "state_variables", {}) or {})))
            rendered = {name for name, _ in model_equations(entry.model, "state")}
            assert declared <= rendered, f"{family.label}: {declared - rendered} never rendered"


def test_equations_none_leaves_them_bare(study):
    report = study.report("qmd", part="all", equations="none")
    assert "{#eq-" not in report and r"\tag{" not in report


def test_orientation_can_be_pinned(study):
    """`auto` keeps the table narrow; pinning it keeps the Methods' shape stable."""
    rows = study.report("qmd", part="all", orient="rows")
    columns = study.report("qmd", part="all", orient="columns")
    assert rows != columns


@pytest.mark.parametrize("bad", ["latex", "docx"])
def test_unknown_format_is_refused(study, bad):
    with pytest.raises(ValueError):
        study.report(bad)


def test_unknown_part_is_refused(study):
    with pytest.raises(ValueError):
        study.report("qmd", part="appendix")


def test_a_label_does_not_repeat_the_id_the_heading_carries(study):
    """Recipes open a label with the experiment's own number, giving "Experiment 30: Exp 30 …".

    Six of Schirner2023's ten read that way, and the dash the recipe used to attach the number went with it.
    """
    from tvbo.report.document.experiments import experiment_title

    exp = SimpleNamespace(id=30, label="Exp 30 — FIC+EIB tuning (group-avg)")
    assert experiment_title(exp) == "FIC+EIB tuning (group-avg)"
    assert experiment_title(SimpleNamespace(id=3, label="Experiment 3: driven")) == "driven"
    assert experiment_title(SimpleNamespace(id=7, label="Isolated column")) == "Isolated column"
    assert experiment_title(SimpleNamespace(id=7, label="Exp 70 revisited")) == "Exp 70 revisited"


def test_an_identity_half_of_the_coupling_is_a_clause_not_an_equation(study):
    """`c_pre = local_states` and `c_post = gx` state nothing, and `local_states` is an alias token `symbolic()` substitutes — printed raw it typesets as a variable."""
    from tvbo.report.document.equations import Equations, coupling_of

    coupling = coupling_of([study.get_experiment(i) for i in study.experiment_ids()])[0]
    prose = coupling.report(equations=Equations("semantic", "qmd"))
    assert "no post-synaptic transformation" in prose
    assert "local_states" not in prose and "c_{\\text{post}}" not in prose


# ── An equation reaches the report by being rendered, never by being typed ──────────────


def test_a_hand_written_equation_is_reported(tmp_path):
    """Pang2023 hand-set the paper's PDE above a section explaining it is not integrated."""
    from tvbo.report.document.equations import unrendered_equations

    qmd = tmp_path / "report.qmd"
    qmd.write_text("# Methods\n\nThe model is\n\n$$\\dot{x} = -k x.$$\n\nand so on.\n")
    assert unrendered_equations(qmd) == [(5, "\\dot{x} = -k x.")]
    assert unrendered_equations(str(qmd)) == [(5, "\\dot{x} = -k x.")]


def test_a_generated_equation_is_not_reported(tmp_path):
    """Equations `study.report()` emits live inside an executable cell and are the point."""
    from tvbo.report.document.equations import unrendered_equations

    qmd = tmp_path / "report.qmd"
    qmd.write_text('# Methods\n\n```{python}\n#| echo: false\nprint(STUDY.report("qmd"))   # emits $$\\dot{x} = -k x$$\n```\n')
    assert unrendered_equations(qmd) == []


def test_the_reported_line_number_survives_a_stripped_cell(tmp_path):
    """The cell is replaced by its own newlines, so a later equation keeps its true line."""
    from tvbo.report.document.equations import unrendered_equations

    qmd = tmp_path / "report.qmd"
    qmd.write_text("```{python}\na = 1\nb = 2\n```\n\n$$E = mc^2$$\n")
    assert unrendered_equations(qmd) == [(6, "E = mc^2")]


# ── A grid too small to be a float is a sentence ────────────────────────────────────────


@pytest.mark.parametrize(
    "rows,expected",
    [
        ([["`Q`", "stimulus"]], "Event `Q` (Type: stimulus)."),
        ([["50", "2000 ms"], ["51", "7000 ms"]], "Event 50 (Type: 2000 ms); Event 51 (Type: 7000 ms)."),
    ],
)
def test_a_grid_too_small_to_be_a_float_is_written_as_a_sentence(rows, expected):
    """A captioned float tells the reader to look something up; two numbers do not earn one.

    Pang2023 spent a numbered table on the fact that its model declares one event, and Schirner2023 spent one on two experiments differing only in duration.
    """
    from tvbo.report.document.tables import table_or_prose

    assert table_or_prose(["Event", "Type"], rows) == expected


def test_a_grid_large_enough_stays_a_table():
    from tvbo.report.document.tables import table_or_prose

    assert table_or_prose(["Event", "Type"], [["a", "1"], ["b", "2"], ["c", "3"]]).startswith("|")


def test_a_one_row_table_still_renders_as_a_table():
    """The shared primitive does not collapse on row count: 13 curated models are single-state.

    `state_variable_table`, `param_table` and the scorecard have no subject column for a sentence to name, and `read_md_tables` is documented as md_table's inverse.
    """
    from tvbo.report.document.tables import md_table, read_md_tables

    one_row = md_table(["Parameter", "Value"], [["sigma", "0.01"]])
    assert one_row.startswith("|")
    assert read_md_tables(one_row)[0].rows == [{"Parameter": "sigma", "Value": "0.01"}]


def test_a_grid_down_to_one_column_is_a_list_not_a_table():
    """A one-column float spends a number and a caption restating the heading above it.

    Column dropping gets there on its own: a coupling whose terms carry no value, unit or description leaves `| Term |` and nothing else.
    """
    from tvbo.report.document.tables import md_table

    assert md_table(["Term", "Value"], [["$c_1$", ""], ["$c_2$", ""]]) == "$c_1$, $c_2$"
    assert md_table(["A", "B"], [["", ""], ["", ""]]) == ""


def test_prose_keeps_its_caption_as_a_lead_in():
    """The observations caption carries the settings lifted out of the rows.

    Dropping it on the prose path took `time_scale = ms` — chosen by nobody, stated nowhere else — out of the report entirely.
    """
    from tvbo.report.document.tables import captioned

    out = captioned("Observation bold (Source: S).", "What each records. Throughout, time_scale = ms.", "obs", "qmd")
    assert out == "What each records. Throughout, time_scale = ms.\n\nObservation bold (Source: S).\n"
    assert "tbl-" not in out


def test_experiment_ids_are_listed_in_numeric_order():
    """Ordering ids as text gives 1, 2, 20, 21, 3 — Deco2014 listed ten exactly that way."""
    from tvbo.report.document.values import id_text

    assert id_text([1, 2, 20, 21, 3, 30]) == "1, 2, 3, 20, 21, 30"


def test_a_pipeline_step_is_named_by_what_the_recipe_calls_it():
    """Reading `callable` first printed Deco2014's five named steps as `? → ? → fftconvolve → ? → ?`."""
    from tvbo.report.document.experiments import pipeline_text

    steps = [
        SimpleNamespace(name="hemodynamic_response"),
        SimpleNamespace(name="convolve", callable=SimpleNamespace(name="fftconvolve")),
    ]
    assert pipeline_text(steps) == "hemodynamic_response → convolve"


def test_a_step_table_names_the_function_each_step_runs():
    """The per-step table's Function column says how a step is computed, so a named step still shows its implementation, and one that names none shows its name."""
    from tvbo.report.document.experiments import step_function, step_name

    convolve = SimpleNamespace(name="convolve", callable=SimpleNamespace(name="fftconvolve"))
    named = SimpleNamespace(name="hemodynamic_response")
    assert [step_function(s) or step_name(s) for s in (convolve, named)] == ["fftconvolve", "hemodynamic_response"]


# ── The observation table stays dense ───────────────────────────────────────────────────


def test_a_setting_every_observation_shares_is_stated_once(study):
    """A study declares its clock once, so `time_unit` was printed on all 34 rows of one study's table and all 29 of another — the same value, on every line."""
    from tvbo.report.document.experiments import observation_table

    exps = [study.get_experiment(i) for i in study.experiment_ids()]
    obs = observation_table(exps)
    assert "scale = s" in obs.shared
    assert "scale = s" not in obs.table


# ── The coupling's symbols live in the model's glossary ─────────────────────────────────


def _param(value, unit="", description=""):
    return SimpleNamespace(value=value, unit=unit, description=description)


def test_a_coupling_parameter_the_model_already_declares_is_not_listed_twice():
    """Jansen1995's coupling restates the model's sigmoid constants at the model's values.

    They were a second, uncaptioned table after the coupling block — three rows the reader had just read in the glossary.
    """
    from tvbo.report.document.models import symbol_table

    model = SimpleNamespace(state_variables={}, derived_parameters={}, parameters={"e0": _param(2.5), "r": _param(0.56)})
    coupling = SimpleNamespace(parameters={"e0": _param(2.5), "K": _param(1.0, description="gain")})
    table = symbol_table(model, couplings=[coupling])
    assert table.count("$e_{0}$") == 1
    assert "| $K$ | coupling |" in table


def test_a_value_written_two_ways_is_one_setting():
    """`6` and `6.0` compared as text are two settings, and the report then invents a difference: Jansen1995's glossary listed $v_0$ twice, once as a symbol the coupling supposedly introduces."""
    from tvbo.report.document.models import symbol_table

    model = SimpleNamespace(state_variables={}, derived_parameters={}, parameters={"v0": _param(6)})
    coupling = SimpleNamespace(parameters={"v0": _param(6.0)})
    assert symbol_table(model, couplings=[coupling]).count("$v_{0}$") == 1


def _delay_experiment(net):
    return SimpleNamespace(
        id=1,
        references=[],
        network=net,
        connectivity=None,
        part="main",
        integration=SimpleNamespace(unit="ms", method="Heun", step_size=None, duration=None, transient_time=None),
        dynamics=SimpleNamespace(parameters={}),
        explorations=None,
    )


def test_a_delay_stated_on_an_edge_is_reported_beside_a_distance():
    """The comparison table says what the backend integrates: a delay an edge states is the one every backend runs (`Network.delay_source`), whatever distance the edge states beside it."""
    from tvbo.report.document.experiments import experiment_facts

    def connected_by(**stated):
        edge = {"source": 0, "target": 1, "weight": 0.5, "delay": 2.0, **stated}
        return _delay_experiment(Network(nodes=[{"id": 0}, {"id": 1}], edges=[edge]))

    on_edges, beside = connected_by(), connected_by(distance=30.0)
    assert experiment_facts(on_edges)["Delays"] == experiment_facts(beside)["Delays"] == "2 ms"


def test_a_variant_is_described_from_the_model_it_differs_from_least():
    """The third model repeats the second one's equation with another rate, so only the rate is stated, and against the second."""
    from tvbo import Dynamics
    from tvbo.report import document as report

    def model(rhs, rate):
        return Dynamics(name="M", state_variables={"x": {"equation": {"rhs": rhs}}}, parameters={"k": {"value": rate}})

    models = [model("-k*x", 1.0), model("-k*x**3", 1.0), model("-k*x**3", 2.0)]
    exps = [SimpleNamespace(id=i, dynamics=m) for i, m in enumerate(models, 1)]
    (family,) = report.model_families(exps)
    second, third = family.variants
    assert second.reference is family.base and second.change.eq_svars == {"x"}
    assert third.reference is second and not third.change.eq_svars
    assert report.changed_parameters(third) == "$k$ = 2"


def test_a_study_prints_the_coupling_equation_without_its_two_halves(study):
    from tvbo.report import document as report

    prose = report.coupling_prose([study.get_experiment(i) for i in study.experiment_ids()])
    assert "$$" in prose and "synaptic transformation" not in prose and "Incoming states" not in prose


def _recording(ident, **observations):
    return SimpleNamespace(id=ident, network=None, integration=SimpleNamespace(unit="ms"), observations=observations)


def test_a_recorded_quantity_is_told_in_the_words_of_the_recipe():
    """A described observation reads as described, with the expression it reads and its sampling; the name of the function that computes it is no part of the text."""
    from tvbo.report.document.experiments import observation_table

    described = SimpleNamespace(
        label="Rate", source=["r"], period=10.0, pipeline=[SimpleNamespace(name="subsample")], description="Every tenth step."
    )
    bare = SimpleNamespace(label="Input", source=["x"], pipeline=[SimpleNamespace(name="subsample")])
    header, _, *rows = observation_table([_recording(1, rate=described, bare=bare)]).table.splitlines()
    assert [cell.strip() for cell in header.strip("|").split("|")] == ["Quantity", "Experiments", "How it is obtained"]
    assert "Every tenth step. (From $r$; one sample per 10 ms.)" in rows[0] and "subsample" not in rows[0]
    assert "$x$; subsample" in rows[1]


def test_a_sampling_period_is_told_in_the_time_unit_of_its_observation():
    from tvbo.report.document.experiments import observation_table

    slow = SimpleNamespace(label="BOLD", source=["x"], period=2.0, time_unit="s")
    fast = SimpleNamespace(label="Rate", source=["r"], period=10.0)
    table = observation_table([_recording(1, slow=slow, fast=fast)]).table
    assert "one sample per 2 s" in table and "one sample per 10 ms" in table


def test_quantities_obtained_alike_share_one_row():
    from tvbo.report.document.experiments import observation_table

    bands = {
        band: SimpleNamespace(label=f"Similarity, {band} band", description="Of the two matrices.")
        for band in ("delta", "theta")
    }
    rate = SimpleNamespace(label="Rate", description="Mean over time.")
    _, _, *rows = observation_table([_recording(1, **bands), _recording(2, **bands, rate=rate)]).table.splitlines()
    assert len(rows) == 2 and "Similarity: delta band, theta band" in rows[0] and "1, 2" in rows[0]
    beyond = observation_table([_recording(2, **bands, rate=rate)], known=[_recording(1, **bands)]).table
    assert "Rate" in beyond and "Similarity" not in beyond


def test_an_experiment_names_its_noise_and_the_time_before_its_measurement():
    """The time left out precedes the measured one, so the two are not to be subtracted; times of a second or more read in seconds."""
    from tvbo.report.document.experiments import settings_sentence, shared_settings

    def experiment(ident, sigma):
        return SimpleNamespace(
            id=ident,
            dynamics=SimpleNamespace(
                state_variables={"x": SimpleNamespace(name="x"), "y": SimpleNamespace(name="y")}, parameters={}
            ),
            integration=SimpleNamespace(
                unit="ms",
                method="Euler",
                step_size=1.0,
                duration=600000.0,
                transient_time=80000.0,
                noise=SimpleNamespace(parameters={"sigma": SimpleNamespace(value=sigma)}, targets=["x"]),
            ),
        )

    noisy, quiet = [experiment(i, 0.05) for i in (1, 2)], experiment(3, 0.0)
    sentence = settings_sentence(noisy[0])
    assert "independent Gaussian noise of amplitude 0.05 in $x$" in sentence
    assert "measured for 600 s, after 80 s that are left out" in sentence
    assert "no noise" in settings_sentence(quiet, shared_settings([*noisy, quiet])).lower()


@pytest.mark.parametrize(
    "value, text", [(0.00256, "0.00256"), (0.0316227, "0.0316"), (0.8333333, "0.8333"), (40000.0, "40000"), (1e-6, "1e-6")]
)
def test_a_small_number_keeps_three_significant_digits(value, text):
    from tvbo.report.document.values import format_number

    assert format_number(value) == text


def _paired(ident, delay, strength):
    """Two nodes joined by one edge with *delay*, under a linear coupling whose ``a`` shares its name with the model's."""
    return SimulationExperiment.from_dict(
        {
            "id": ident,
            "dynamics": {
                "name": "A",
                "parameters": {"a": {"value": 2.0}},
                "coupling_inputs": {"c_glob": {}},
                "state_variables": {"V": {"equation": {"rhs": "-a*V + c_glob"}}},
            },
            "network": {
                "nodes": [{"id": 0}, {"id": 1}],
                "edges": [{"source": 0, "target": 1, "weight": 1.0, "delay": delay}],
                "coupling": {
                    "c_glob": {
                        "iri": "tvbo:coupling_functions/Linear",
                        "delayed": delay > 0,
                        "incoming_states": ["V"],
                        "parameters": {"a": strength},
                    }
                },
            },
            "integration": {"method": "Euler", "step_size": 0.1, "duration": 10.0},
        }
    )


@pytest.mark.parametrize(
    "path", ["c_glob.a", "coupling.a", "network.coupling.c_glob.parameters.a", "network.coupling.c_glob.parameters.a.value"]
)
def test_a_swept_coupling_parameter_is_told_by_its_range_alone(path):
    from tvbo.report.document.experiments import settings_sentence, shared_settings
    from tvbo.specify.datamodel import Exploration

    paired = _paired(1, 0.0, 0.05)
    paired.explorations = {"e": Exploration(name="e", space={path: {"domain": {"lo": 0, "hi": 1, "n": 3}}})}
    sentence = settings_sentence(paired)
    assert "sweeping $a$ over [0, 1]" in sentence and "= 0.05" not in sentence
    shared = shared_settings([_paired(2, 0.0, 0.05), _paired(3, 0.0, 0.05), paired])
    assert "coupling" in shared and "no coupling" not in settings_sentence(paired, shared)


def test_a_connection_states_its_weight_and_delay_however_they_are_declared():
    """Connections of one synapse that differ in their weights alone stand in rows of their own."""
    from tvbo.report.document.networks import connection_table

    edges = [
        {"source": 0, "target": 1, "weight": 1.5, "delay": 2.0, "dynamics": "S"},
        {"source": 1, "target": 0, "parameters": {"weight": {"value": -4.0, "unit": "nS"}}, "dynamics": "S"},
    ]
    network = Network.model_validate({"nodes": [{"id": 0}, {"id": 1}], "edges": edges})
    header, _, first, second = connection_table(network).splitlines()
    assert "Weight" in header and "Delay" in header
    assert "| 1.5 | 2 |" in first and "-4 $" in second


def test_experiments_that_differ_in_their_connections_alone_say_so():
    """The coupling strength is named as the coupling's where the model has a parameter of that name, and a network without delays states none."""
    from tvbo.report.document.experiments import settings_sentence, shared_settings

    pair = [_paired(1, 1.0, 0.05), _paired(2, 5.0, 0.5)]
    first, second = (settings_sentence(exp, shared_settings(pair)) for exp in pair)
    assert "coupling $a$ = 0.05" in first and "delays of 1 ms" in first
    assert "coupling $a$ = 0.5" in second and "delays of 5 ms" in second
    undelayed = settings_sentence(_paired(3, 0.0, 0.05)).lower()
    assert "delay" not in undelayed and "speed" not in undelayed


@pytest.mark.parametrize("targets, driven", [(None, "$x$ and $y$"), (["x"], "$x$")])
def test_the_noise_of_a_network_with_a_model_per_node_is_stated(targets, driven):
    """A noise that names its state variables may name those of one model alone, and a connection may hold its coupling."""
    from tvbo import SimulationExperiment
    from tvbo.report.document.experiments import settings_sentence

    model = {
        name: {"name": name, "state_variables": {state: {"equation": {"rhs": f"-{state}"}}}}
        for name, state in (("A", "x"), ("B", "y"))
    }
    exp = SimulationExperiment.from_dict(
        {
            "id": 1,
            "network": {
                "nodes": [{"id": 0, "dynamics": "A"}, {"id": 1, "dynamics": "B"}],
                "edges": [{"source": 0, "target": 1, "coupling": {"name": "Own", "parameters": {"g": {"value": 2.0}}}}],
                "dynamics": model,
            },
            "integration": {
                "method": "Heun",
                "step_size": 0.1,
                "duration": 10.0,
                "noise": {"parameters": {"sigma": {"value": 0.1}}, **({"targets": targets} if targets else {})},
            },
        }
    )
    assert f"independent Gaussian noise of amplitude 0.1 in {driven}, measured" in settings_sentence(exp)


@pytest.mark.parametrize(
    ("declared", "told"),
    [
        ({}, "independent Gaussian noise of amplitude 0.1 in $x$"),
        ({"additive": False}, "independent multiplicative Gaussian noise of amplitude 0.1 in $x$"),
        ({"noise_type": "ou"}, "independent Ornstein-Uhlenbeck noise (correlation time 5) of amplitude 0.1 in $x$"),
        ({"equation": {"rhs": "sigma * xi"}}, "independent noise of amplitude 0.1 in $x$"),
    ],
)
def test_the_noise_of_a_run_is_told_by_the_process_it_declares(declared, told):
    from tvbo.report.document.experiments import _noise_clause

    noise = {"parameters": {"sigma": {"value": 0.1}, "ntau": {"value": 5.0 if "noise_type" in declared else 0.0}}, **declared}
    experiment = SimulationExperiment(
        id=1,
        dynamics={"name": "M", "state_variables": {"x": {"equation": {"rhs": "-x"}, "noise": noise}}},
        integration={"method": "Heun", "step_size": 0.1, "duration": 1.0},
    )
    assert _noise_clause(experiment, None) == told


def test_a_parameter_that_two_explorations_sweep_is_told_by_the_range_one_of_them_gives():
    from tvbo.report.document.experiments import _sweep_clause

    explorations = {
        "listed": {"space": {"a": {"explored_values": [1.0, 2.0]}}},
        "unstated": {"space": {"a": {"parameter": "a"}}},
    }
    model = {"name": "M", "parameters": {"a": {"value": 1.0}}, "state_variables": {"x": {"equation": {"rhs": "-a * x"}}}}
    assert _sweep_clause(SimulationExperiment(id=1, dynamics=model, explorations=explorations)) == "sweeping $a$ over {1, 2}"
