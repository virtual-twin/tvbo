"""Replication targets declared under ``SimulationStudy.targets``: the pairs container, the scorecard and the report tables tvbo writes from them.

A toy study holds five targets over analysis containers written here, standing in for what its declared analyses produce: an identity checked against a tolerance, a speed-up whose criterion is also evaluated on the published side, a comparison bound to another container, a claim waiting on a run, and a blocked one. The containers are written through the layout's own path helper, so the fixture cannot name them differently from the code under test.
"""

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

import tvbo
from tvbo.run.analysis import targets as T
from tvbo.run.analysis.replication import ANALYSIS_NAME, conforms
from tvbo.specify.datamodel import DataRef
from tvbo.specify.sources.study_layout import study_path

ANALYSES = ["identity", "speedup", "published_speedup", "couplings", "never_run"]

STUDY = f"""\
title: Toy replication
label: toy
key: toy
experiments: []
analyses:
{"".join(f"  - {{name: {n}, callable: {{name: produce, module: toy_analysis}}}}{chr(10)}" for n in ANALYSES)}targets:
  - id: T1
    label: Equal weights
    claim: {{statement: "The normative weights equal the published ones", quote: "The normative weights equal the published ones.", locus: Results, central: true}}
    figures: ["8a"]
    quantities:
      - name: weights_max
        published: {{value: 1.0, provenance: printed, locus: Methods}}
        reproduced: {{used: {{analysis: identity, output: ours}}, reduce: max}}
      - name: weights_diff
        reproduced: {{used: {{analysis: identity, output: max_abs_diff}}}}
    tests:
      - {{label: max abs difference of the weights, value: weights_diff, criteria: [{{op: lt, bound: 1.0e-9, basis: set here}}], rationale: it is what the claim says}}
  - id: T2
    label: Faster than the reference
    claim: {{statement: "Simulations run faster than the reference", quote: "Simulations run faster than the reference.", locus: Results, central: true}}
    figures: ["6a", "6c"]
    quantities:
      - name: min_ratio
        unit: x
        published: {{used: {{analysis: published_speedup, output: min_ratio}}, provenance: released_array, locus: Source Data 6a}}
        reproduced: {{used: {{analysis: speedup, output: min_ratio, sel: {{speedup_row: ours}}}}}}
      - name: mean_ratio
        unit: x
        published: {{value: 57.5, provenance: printed, locus: Fig. 6 caption}}
        reproduced: {{used: {{analysis: speedup, output: mean_ratio, sel: {{speedup_row: ours}}}}}}
    tests:
      - {{label: smallest ratio, value: min_ratio, criteria: [{{op: gt, bound: 1, basis: set here}}], rationale: it is what the claim says}}
      - {{label: mean ratio within 10 % of the printed one, value: "abs(mean_ratio - published(mean_ratio)) / published(mean_ratio)", criteria: [{{op: le, bound: 0.1, basis: set here}}], rationale: it is what the claim says}}
  - id: T3
    label: Larger coupling
    claim: {{statement: "The constrained fit ends at a larger coupling", quote: "The constrained fit ends at a larger coupling.", locus: Results, central: false}}
    kind: configured
    quantities:
      - name: g_constrained
        reproduced: {{used: {{analysis: couplings, output: constrained}}}}
      - name: g_combined
        published: {{value: 0.4, provenance: axis_read, locus: Fig. 5c}}
        reproduced: {{used: {{analysis: couplings, output: combined}}}}
      - name: g_winner
        reproduced: {{used: {{analysis: couplings, output: winner}}}}
    tests:
      - {{label: "coupling of the constrained fit against the combined one, Exp {{g_winner:.0f}} as the best reading", value: g_constrained, criteria: [{{op: gt, bound: g_combined, basis: set here}}], rationale: it is what the claim says}}
  - id: T4
    label: Waiting on a run
    claim: {{statement: "A claim waiting on a run", quote: "A claim waiting on a run.", locus: Results, central: false}}
    quantities:
      - name: pending_rho
        published: {{value: 0.5, provenance: printed, locus: Results}}
        reproduced: {{used: {{analysis: never_run, output: rho}}}}
      - name: unsourced_time
        unit: s
        published: {{value: 910, provenance: printed, locus: Fig. 2d}}
    tests:
      - {{label: rho, value: pending_rho, criteria: [{{op: ge, bound: 0.4, basis: set here}}], rationale: it is what the claim says}}
  - id: T5
    label: Out of scope
    claim: {{statement: "A claim declared out of scope", quote: "A claim declared out of scope.", locus: Results, central: false}}
    status: blocked
    reason: the beta-band data are not released
"""


def _write(root: Path, name: str, data: dict, coords=None) -> None:
    from tvbo.specify.sources.containers import analysis_container_path

    path = analysis_container_path(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({f"observation__{k}": v for k, v in data.items()}, coords=coords).to_netcdf(path, engine="h5netcdf")


def _couplings(results, constrained=0.9):
    _write(
        results,
        "couplings",
        {"constrained": xr.DataArray(constrained), "combined": xr.DataArray(0.5), "winner": xr.DataArray(820)},
    )


@pytest.fixture
def toy(tmp_path):
    """The toy study and its results directory, with every container but ``never_run`` written."""
    spec = tmp_path / "toy.yaml"
    spec.write_text(STUDY, encoding="utf-8")
    results = study_path("results", root=tmp_path)
    _write(results, "identity", {"ours": xr.DataArray([0.2, 1.0, 0.5], dims=["node"]), "max_abs_diff": xr.DataArray(2.0e-16)})
    row = {"speedup_row": ["ours", "published"]}
    _write(
        results,
        "speedup",
        {
            "min_ratio": xr.DataArray([3.0, 6.7], dims=["speedup_row"]),
            "mean_ratio": xr.DataArray([55.0, 57.5], dims=["speedup_row"]),
        },
        row,
    )
    _write(results, "published_speedup", {"min_ratio": xr.DataArray(0.8)})
    _couplings(results)
    return tvbo.SimulationStudy.from_file(str(spec)), results


def _by_target(rows):
    return {r["target"]: r for r in rows}


def _one(tmp_path, value, op="lt", bound=1, label=None, data=None, quantity="x", reduce=None):
    """A study of one target with one test over the quantity *quantity*, read from analysis ``a`` output ``x``, and its results directory with ``a`` holding *data*."""
    reproduced = {"used": {"analysis": "a", "output": "x"}, **({"reduce": reduce} if reduce else {})}
    criterion = {"op": op, "bound": bound, "basis": "set here"}
    test = {"value": value, "criteria": [criterion], "rationale": "it is the claim", **({"label": label} if label else {})}
    spec = tmp_path / "one.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "title": "one",
                "label": "one",
                "key": "one",
                "experiments": [],
                "analyses": [{"name": "a", "callable": {"name": "produce", "module": "toy_analysis"}}],
                "targets": [
                    {
                        "id": "X1",
                        "claim": {"statement": "x is small", "quote": "x is small", "locus": "p. 1"},
                        "quantities": [{"name": quantity, "reproduced": reproduced}],
                        "tests": [test],
                    }
                ],
            },
            sort_keys=False,
        )
    )
    results = study_path("results", root=tmp_path)
    if data is not None:
        _write(results, "a", {"x": xr.DataArray(np.asarray(data))})
    return tvbo.SimulationStudy.from_file(str(spec)), results


def T_path(results, name):
    from tvbo.specify.sources.containers import analysis_container_path

    return analysis_container_path(results, name)


def test_targets_load_typed(toy):
    study, _ = toy
    assert [t.id for t in study.targets] == ["T1", "T2", "T3", "T4", "T5"]
    assert T.as_text(study.targets[2].kind) == "configured" and T.as_text(study.targets[0].kind) == "measured"
    assert study.targets[1].quantities[0].published.used.analysis == "published_speedup"
    assert study.targets[0].quantities[0].join_sound is True


def test_pairs_conform_and_partition_the_published_quantities(toy):
    study, results = toy
    T.write(study, results)
    with xr.open_dataset(T_path(results, ANALYSIS_NAME), engine="h5netcdf") as ds:
        assert conforms(ds) == []
        quantity = [str(q) for q in ds["observation__quantity"].values]
        assert quantity == ["weights_max", "min_ratio", "mean_ratio", "g_combined"]
        assert [str(q) for q in ds["observation__pending"].values] == ["pending_rho"]
        assert [str(q) for q in ds["observation__unsourced"].values] == ["unsourced_time"]
        assert ds["observation__unreadable"].size == 0
        published = dict(zip(quantity, ds["observation__published"].values, strict=True))
        reproduced = dict(zip(quantity, ds["observation__reproduced"].values, strict=True))
        assert published["min_ratio"] == 0.8 and reproduced["min_ratio"] == 3.0
        assert reproduced["weights_max"] == 1.0
        kinds = dict(zip(quantity, ds["observation__kind"].values.astype(str), strict=True))
        assert kinds["g_combined"] == "configured" and kinds["min_ratio"] == "measured"
        assert (
            dict(zip(quantity, ds["observation__reproduced_from"].values.astype(str), strict=True))["min_ratio"]
            == "ana-speedup:min_ratio"
        )
        assert (
            dict(zip(quantity, ds["observation__published_provenance"].values.astype(str), strict=True))["g_combined"]
            == "axis_read"
        )


def test_the_target_containers_carry_their_inputs_and_digest(toy):
    """Each container's sidecar names what it was written from, what it read and the digest of the declaration, as an analysis sidecar does."""
    from tvbo.specify.sources.result_records import sidecar_path

    study, results = toy
    for path in T.write(study, results):
        record = yaml.safe_load(sidecar_path(path).read_text())
        assert record["declaration_digest"] == T.declaration_digest(study)
        assert {"analysis": "speedup", "output": "min_ratio"} in record["used"]
        assert record["outputs"]


def test_scorecard_states_every_target(toy):
    study, results = toy
    rows = _by_target(T.score(study, results))
    assert rows["T1"]["status"] == T.REPLICATED
    assert rows["T1"]["detail"] == "max abs difference of the weights = 2e-16 [lt 1e-09]: passes"
    assert rows["T1"]["value"] == 2.0e-16 and rows["T1"]["n_checks"] == 1
    assert rows["T2"]["status"] == T.REPLICATED
    assert rows["T4"]["status"] == T.NOT_TESTED and rows["T4"]["detail"] == "no container: ana-never_run"
    assert np.isnan(rows["T4"]["value"])
    assert rows["T5"]["status"] == T.NOT_TESTED and rows["T5"]["detail"] == "the beta-band data are not released"


def test_a_bound_reads_another_container_and_a_label_names_the_reading(toy):
    study, results = toy
    row = _by_target(T.score(study, results))["T3"]
    assert row["status"] == T.REPLICATED
    assert (
        row["detail"]
        == "coupling of the constrained fit against the combined one, Exp 820 as the best reading = 0.9 [gt 0.5]: passes"
    )


def test_missing_containers_are_named_values_first(toy):
    study, results = toy
    T_path(results, "couplings").unlink()
    row = _by_target(T.score(study, results))["T3"]
    assert row["status"] == T.NOT_TESTED and row["detail"] == "no container: ana-couplings"


def test_a_multi_valued_reading_needs_a_reduce(toy):
    study, results = toy
    study.targets[0].quantities[0].reproduced.reduce = None
    rows, _, _, unreadable = T.pairs(study, results)
    assert "declare a `reduce`" in unreadable["weights_max"]
    assert "weights_max" not in [r["quantity"] for r in rows]


@pytest.mark.parametrize("reduce", ["max", "min", "mean", "median", "std", "iqr", None])
def test_a_reading_that_selects_nothing_is_refused_naming_it(tmp_path, reduce):
    study, results = _one(tmp_path, "x", data=np.array([], dtype=float), reduce=reduce)
    row = T.score(study, results)[0]
    assert row["status"] == T.NOT_TESTED and row["detail"] == "cannot be evaluated: ana-a:x selects no value"


def test_an_all_nan_reading_reduces_to_a_nan_reading(tmp_path):
    study, results = _one(tmp_path, "x", data=[np.nan, np.nan], reduce="median")
    assert T.score(study, results)[0]["detail"] == "x = nan [lt 1]: non-finite reading"


def test_eq_compares_integral_values_only(tmp_path):
    study, results = _one(tmp_path, "x", op="eq", bound=1, data=True)
    assert T.score(study, results)[0]["status"] == T.REPLICATED
    for noisy in (0.1 + 0.2, 1 - 1e-12):
        study, results = _one(tmp_path, "x", op="eq", bound=1, data=noisy)
        row = T.score(study, results)[0]
        assert row["status"] == T.NOT_TESTED and "`eq` compares counts and flags" in row["detail"]
    study, _ = _one(tmp_path, "x", op="eq", bound=0.3)
    with pytest.raises(ValueError, match="`eq` compares counts and flags"):
        T.check(study)


def test_a_text_reading_is_refused(tmp_path):
    study, results = _one(tmp_path, "x", op="eq", data="ours")
    row = T.score(study, results)[0]
    assert row["status"] == T.NOT_TESTED and "ana-a:x holds text" in row["detail"]


def test_a_reading_one_target_cannot_take_leaves_every_other_verdict_standing(toy):
    """T1 reads an output its container lacks and T3 an `eq` on a noisy flag; both are not tested, with the reason, and T2 keeps its verdict and its pairs."""
    study, results = toy
    study.targets[0].quantities[1].reproduced.used.output = "nothing"
    _couplings(results, constrained=1 - 1e-12)
    study.targets[2].tests[0].criteria[0].op, study.targets[2].tests[0].criteria[0].bound = "eq", 1
    rows = _by_target(T.score(study, results))
    assert rows["T1"]["status"] == T.NOT_TESTED and "ana-identity:max_abs_diff" not in rows["T1"]["detail"]
    assert rows["T1"]["detail"].startswith("cannot be evaluated: ana-identity:nothing")
    assert rows["T3"]["status"] == T.NOT_TESTED and "`eq` compares counts and flags" in rows["T3"]["detail"]
    assert rows["T2"]["status"] == T.REPLICATED
    T.write(study, results)
    assert [r["quantity"] for r in T.pairs(study, results)[0]] == ["weights_max", "min_ratio", "mean_ratio", "g_combined"]


@pytest.mark.parametrize(
    ("expression", "want"),
    [
        ("max(x, 2)", 4.0),
        ("min(x, 2)", 2.0),
        ("log10(x * 25)", 2.0),
        ("sqrt(x)", 2.0),
        ("abs(2 - x)", 2.0),
        ("exp(0) + x ** 2 % 5", 2.0),
        ("-x / 2", -2.0),
        ("log(exp(x))", 4.0),
    ],
)
def test_the_criterion_grammar_evaluates_its_vocabulary(tmp_path, expression, want):
    study, results = _one(tmp_path, expression, op="gt", bound=-100, data=4.0)
    assert T.score(study, results)[0]["value"] == pytest.approx(want)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('touch pwned')",
        "lambdify((), '\\137\\137import\\137\\137')()",
        "Max(x, 2)",
        "mean(x)",
        "x if x > 2 else 2",
        "x.real",
        "x[0]",
        "abs(x=x)",
        "'text'",
        "published(2)",
    ],
)
def test_anything_outside_the_criterion_grammar_is_refused_before_it_runs(tmp_path, expression):
    """The reviewer's payload ran `os.system` through SymPy; no construct outside numbers, names, arithmetic and the listed functions reaches an evaluator, and no file is touched."""
    study, results = _one(tmp_path, expression, data=4.0)
    with pytest.raises(ValueError, match="outside the criterion grammar|is not an expression"):
        T.check(study)
    with pytest.raises(ValueError):
        T.score(study, results)
    assert not (Path.cwd() / "pwned").exists()


@pytest.mark.parametrize("name", ["exp", "E", "I", "pi", "S", "N", "beta", "Symbol", "log"])
def test_a_quantity_may_take_a_function_or_constant_name(tmp_path, name):
    study, results = _one(tmp_path, f"{name} + 0", quantity=name, data=0.5)
    assert T.score(study, results)[0]["value"] == 0.5


@pytest.mark.parametrize(
    "expression",
    ["-" * 50000 + "x", " + ".join(["x"] * 200000), "-" * 1500 + "x", "(" * 300 + "x" + ")" * 300],
    ids=["long-unary", "long-sum", "deep-unary", "deep-parens"],
)
def test_an_expression_too_long_or_too_deep_is_refused_in_the_collector(tmp_path, expression):
    study, _ = _one(tmp_path, expression)
    with pytest.raises(ValueError, match="`targets:` is malformed") as refused:
        T.check(study)
    assert (
        "longer than" in str(refused.value)
        or "nests too deeply" in str(refused.value)
        or "not an expression" in str(refused.value)
    )


def test_a_label_spec_that_cannot_format_a_number_is_refused(tmp_path):
    study, _ = _one(tmp_path, "x", label="Exp {x:d}")
    with pytest.raises(ValueError, match=r"label field \{x:d\} does not format a number"):
        T.check(study)


def test_a_quantity_named_like_a_keyword_is_refused(tmp_path):
    study, _ = _one(tmp_path, "x", quantity="lambda")
    with pytest.raises(ValueError, match="'lambda' is a Python keyword"):
        T.check(study)


def test_a_latex_label_passes_and_only_quantity_fields_are_filled(tmp_path):
    study, results = _one(tmp_path, "x", label=r"FC $\rho_{xy}$ at {x:.1f}", data=0.5)
    T.check(study)
    assert T.score(study, results)[0]["detail"] == r"FC $\rho_{xy}$ at 0.5 = 0.5 [lt 1]: passes"


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            lambda s: setattr(s.targets[2].tests[0].criteria[0], "bound", "g_nowhere"),
            "'g_nowhere' is no quantity of the study",
        ),
        (
            lambda s: setattr(s.targets[1].quantities[1], "name", "min_ratio"),
            "quantity 'min_ratio' is declared more than once",
        ),
        (
            lambda s: setattr(s.targets[0].quantities[0].published, "used", s.targets[1].quantities[0].published.used),
            "states either a `value` or a `used` reading",
        ),
        (lambda s: setattr(s.targets[0].quantities[0].published, "runs", 0), "`runs` is 0"),
        (lambda s: setattr(s.targets[4], "reason", None), "a declared status needs a `reason`"),
        (
            lambda s: setattr(s.targets[3].tests[0], "value", "unsourced_time"),
            "quantity 'unsourced_time' has no reproduced side to read",
        ),
        (
            lambda s: setattr(s.targets[0].quantities[0].reproduced.used, "analysis", "no_such_analysis"),
            "reads analysis 'no_such_analysis', which the study does not declare",
        ),
        (
            lambda s: (
                setattr(s.targets[0].quantities[0].reproduced.used, "experiment", 7)
                or setattr(s.targets[0].quantities[0].reproduced.used, "analysis", None)
            ),
            "reads experiment 7, which the study does not declare",
        ),
        (
            lambda s: setattr(s.analyses[0], "persist", False),
            "reads analysis 'identity', which keeps no container",
        ),
    ],
)
def test_malformed_targets_are_refused(toy, edit, message):
    study, _ = toy
    edit(study)
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")):
        T.check(study)


def test_an_analysis_may_not_take_a_target_container_name(toy):
    study, _ = toy
    study.analyses = [*study.analyses, tvbo.specify.datamodel.Analysis(name="target_scores")]
    with pytest.raises(ValueError, match="'target_scores' would be overwritten"):
        T.check(study)


BLOCKED_QUANTITY = """\
    quantities:
      - name: fasttvb_time
        unit: s
        published: {value: 6.0, provenance: printed, locus: Table S5}
        reproduced: {used: {analysis: fasttvb_runtime, output: time_s}}
    tests:
      - {label: fastTVB faster than tvboptim, value: fasttvb_time, criteria: [{op: lt, bound: 38, basis: set here}], rationale: it is what the claim says}
"""
"""A quantity and a criterion for T5 that read the timing of an analysis the toy study does not declare, as a target blocked on a run tvbo cannot make reads."""


def _with_blocked_quantity(tmp_path, text=STUDY + BLOCKED_QUANTITY):
    spec = tmp_path / "toy.yaml"
    spec.write_text(text, encoding="utf-8")
    return tvbo.SimulationStudy.from_file(str(spec))


def test_a_target_with_a_declared_status_reads_nothing(toy, tmp_path):
    """T5 is blocked, so the analysis its quantity reads need not exist: it is checked, read and recorded nowhere, and T5 scores its declared status."""
    from tvbo.specify.sources.result_records import sidecar_path

    _, results = toy
    study = _with_blocked_quantity(tmp_path)
    T.check(study)
    row = _by_target(T.score(study, results))["T5"]
    assert (row["status"], row["detail"], row["published_status"]) == (T.NOT_TESTED, "the beta-band data are not released", "")
    assert "fasttvb_runtime" not in {str(ref.analysis) for ref in T.references(study)}
    assert not T.reads_any(study, analyses={"fasttvb_runtime"})
    for path in T.write(study, results):
        assert "fasttvb_runtime" not in sidecar_path(path).read_text()
    with xr.open_dataset(T_path(results, ANALYSIS_NAME), engine="h5netcdf") as ds:
        listed = {
            str(q) for name in ("quantity", "pending", "unsourced", "unreadable") for q in ds[f"observation__{name}"].values
        }
    assert "fasttvb_time" not in listed and "weights_max" in listed
    assert "fasttvb_time" not in {row["quantity"] for row in T.evaluate(study, results)[2]}


def test_a_run_records_and_warns_of_nothing_for_a_reference_only_a_blocked_target_holds(toy, tmp_path, caplog):
    """A container stands where T5's reading points, so a followed reference would be recorded as an input of the target containers and a re-run of it would name the scorecard stale; neither happens."""
    from tvbo.run.study.analyses import warn_stale_analyses, write_targets
    from tvbo.specify.sources.result_records import sidecar_path

    _, results = toy
    study = _with_blocked_quantity(tmp_path)
    _write(results, "fasttvb_runtime", {"time_s": xr.DataArray(6.0)})
    spec = str(tmp_path / "toy.yaml")
    for path in write_targets(study, spec):
        used = yaml.safe_load(sidecar_path(path).read_text())["provenance"]["activities"][0]["used"]
        assert any("ana-identity" in u for u in used) and not any("fasttvb" in u for u in used)
    with caplog.at_level(logging.WARNING, logger="tvbo"):
        warn_stale_analyses([], spec, None, recomputed={"fasttvb_runtime"}, study=study)
    assert "--targets" not in caplog.text


def test_a_target_without_a_status_is_refused_the_reading_a_blocked_one_keeps(tmp_path):
    study = _with_blocked_quantity(
        tmp_path,
        (STUDY + BLOCKED_QUANTITY).replace("    status: blocked\n    reason: the beta-band data are not released\n", ""),
    )
    with pytest.raises(
        ValueError, match="quantity fasttvb_time: reads analysis 'fasttvb_runtime', which the study does not declare"
    ):
        T.check(study)


def test_a_scored_criterion_reads_a_quantity_of_a_target_with_a_declared_status_only_by_its_literal(toy, tmp_path):
    """T1 is scored and T5 blocked: T1 may pin the printed value of T5's quantity, which reads nothing, but not read its reproduced side, whose reference nothing resolves."""
    _, results = toy
    study = _with_blocked_quantity(tmp_path)
    study.targets[0].tests[0].criteria[0].bound = "published(fasttvb_time)"
    T.check(study)
    assert _by_target(T.score(study, results))["T1"]["detail"] == "max abs difference of the weights = 2e-16 [lt 6]: passes"
    study.targets[0].tests[0].criteria[0].bound = "fasttvb_time"
    with pytest.raises(
        ValueError,
        match=r"target T1, test 'max abs difference of the weights': reads quantity 'fasttvb_time' of target T5, which declares status 'blocked'",
    ):
        T.check(study)


def test_no_produced_pair_still_writes_a_conforming_container(tmp_path):
    spec = tmp_path / "toy.yaml"
    spec.write_text(STUDY, encoding="utf-8")
    study = tvbo.SimulationStudy.from_file(str(spec))
    results = study_path("results", root=tmp_path)
    T.write(study, results)
    with xr.open_dataset(T_path(results, ANALYSIS_NAME), engine="h5netcdf") as ds:
        assert conforms(ds) == [] and ds.sizes.get("pair", 0) == 0
        assert len(ds["observation__pending"]) == 5


def test_a_scorecard_written_from_another_declaration_is_stale(toy):
    from tvbo.report.checks import study as study_checks

    study, results = toy
    T.write(study, results)
    assert study_checks.stale_analyses(study, results) == []
    study.targets[2].tests[0].criteria[0].bound = 2
    stale = study_checks.stale_analyses(study, results)
    assert any(ANALYSIS_NAME in s for s in stale) and any(T.SCORECARD_NAME in s for s in stale)


def test_a_partial_run_names_the_scorecard_it_left_stale(toy, tmp_path, caplog):
    from tvbo.run.study.analyses import warn_stale_analyses

    study, results = toy
    T.write(study, results)
    with caplog.at_level(logging.WARNING, logger="tvbo"):
        warn_stale_analyses([], str(tmp_path / "toy.yaml"), None, recomputed={"couplings"}, study=study)
    assert "--targets" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="tvbo"):
        warn_stale_analyses([], str(tmp_path / "toy.yaml"), None, recomputed={"unrelated"}, study=study)
    assert "--targets" not in caplog.text


def test_the_pairs_check_runs_for_a_study_that_declares_targets(toy):
    from tvbo.report.checks import study as study_checks

    study, results = toy
    path = T_path(results, ANALYSIS_NAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"observation__quantity": xr.DataArray(["q"], dims=["pair"])}).to_netcdf(path, engine="h5netcdf")
    assert study_checks.pairs_problems(study, results)


def test_a_study_run_and_the_cli_write_the_target_containers(toy, tmp_path):
    from typer.testing import CliRunner

    from tvbo.cli import app

    study, results = toy
    result = CliRunner().invoke(app, ["run", str(tmp_path / "toy.yaml"), "--targets"])
    assert result.exit_code == 0, result.output
    assert T_path(results, T.SCORECARD_NAME).exists() and T_path(results, ANALYSIS_NAME).exists()
    with xr.open_dataset(T_path(results, T.SCORECARD_NAME), engine="h5netcdf") as ds:
        assert [str(s) for s in ds["observation__status"].values] == [*[T.REPLICATED] * 3, T.NOT_TESTED, T.NOT_TESTED]
        assert list(ds["target_scores_row"].values.astype(str)) == ["T1", "T2", "T3", "T4", "T5"]


RUN = """\
title: Run
label: run
key: run
experiments: []
analyses:
  - name: halve
    execution: {backend: tvboptim}
    equation: {rhs: "x / 2"}
    arguments:
      x: {value: 0.5}
targets:
  - id: R1
    label: Half
    claim: {statement: The half is small, quote: The half is small., locus: p. 1}
    quantities:
      - {name: half, reproduced: {used: {analysis: halve, output: halve}}}
    tests:
      - {value: half, criteria: [{op: lt, bound: BOUND, basis: set here}], rationale: it is what the claim says}
"""


def test_a_whole_study_run_scores_the_targets_after_its_analyses(tmp_path):
    from tvbo.run.study.run import run_study

    spec = tmp_path / "run.yaml"
    spec.write_text(RUN.replace("BOUND", "1"), encoding="utf-8")
    assert run_study(tvbo.SimulationStudy.from_file(str(spec)), str(spec), figures=False)
    with xr.open_dataset(T_path(study_path("results", root=tmp_path), T.SCORECARD_NAME), engine="h5netcdf") as ds:
        assert str(ds["observation__status"].values[0]) == T.REPLICATED and float(ds["observation__value"].values[0]) == 0.25


def test_a_named_analysis_scores_the_targets_unless_it_is_a_step_of_a_workflow(tmp_path):
    """A kit's rule names the directory it reads (``--results-root``), here the one it writes to, which need not hold everything the targets read."""
    from tvbo.run.study.analyses import run_named_analyses

    spec = tmp_path / "run.yaml"
    spec.write_text(RUN.replace("BOUND", "1"), encoding="utf-8")
    results = study_path("results", root=tmp_path)
    run_named_analyses(tvbo.SimulationStudy.from_file(str(spec)), str(spec), "halve", results, reads=results)
    assert T_path(results, "halve").exists() and not T_path(results, T.SCORECARD_NAME).exists()
    run_named_analyses(tvbo.SimulationStudy.from_file(str(spec)), str(spec), "halve")
    assert T_path(results, T.SCORECARD_NAME).exists()


def test_a_failed_scoring_leaves_no_target_container_to_read_as_current(tmp_path, caplog, monkeypatch):
    """The containers an earlier scoring wrote are removed, `stale` and the manuscript gate name them missing, the run reports the failure, and its analyses stand."""
    from tvbo.run.study.manifest import stale_or_missing_analyses
    from tvbo.run.study.run import run_study

    spec = tmp_path / "run.yaml"
    spec.write_text(RUN.replace("BOUND", "1"), encoding="utf-8")
    study, results = tvbo.SimulationStudy.from_file(str(spec)), study_path("results", root=tmp_path)
    assert run_study(study, str(spec), figures=False) and not any(T.container_problems(study, results).values())

    def broken(readings):
        raise OSError("disk full")

    monkeypatch.setattr(T, "_pairs", broken)
    with caplog.at_level(logging.WARNING, logger="tvbo"):
        assert not run_study(study, str(spec), figures=False)
    assert "--targets" in caplog.text and "disk full" in caplog.text
    assert not T_path(results, T.SCORECARD_NAME).exists() and not T_path(results, ANALYSIS_NAME).exists()
    assert all(T.container_problems(study, results).values())
    assert len([s for s in stale_or_missing_analyses(study, results, spec) if "last scoring failed" in s]) == 2
    assert T_path(results, "halve").exists()


REPEATED = """\
title: Repeated runs
label: repeated
key: repeated
experiments:
  - id: 1
    dynamics: {name: M, state_variables: {x: {equation: {rhs: -x}, noise: {parameters: {sigma: {value: 0.1}}}}}}
  - id: 2
    dynamics: {name: M, parameters: {tau: {value: 3.0}}, state_variables: {x: {equation: {rhs: -x/tau}, noise: {parameters: {sigma: {value: 0.0}}}}}}
    explorations:
      noise: {space: [{parameter: M.tau, explored_values: [3.0, 4.0]}]}
  - id: 3
    dynamics: {name: M, parameters: {tau: {used: {experiment: 1, output: x}}}, state_variables: {x: {equation: {rhs: -x/tau}}}}
analyses:
  - name: summary
    arguments:
      noisy: {used: {experiment: 1, output: x}}
      steady: {used: {experiment: 2, output: x, sel: {seed: 0}}}
      fed: {used: {experiment: 3, output: x}}
      seconds: {used: {experiment: 2, output: timing__wall_time}}
      setting: {used: {experiment: 1, output: dynamics.tau}}
    procedure:
      steps:
        doubled: {equation: {rhs: 2 * noisy}}
      output:
        random: {equation: {rhs: doubled + steady}}
        fixed: {equation: {rhs: steady * setting}}
        inherited: {equation: {rhs: fed + 1}}
        time: {equation: {rhs: seconds + noisy}}
targets:
  - id: T1
    claim: {statement: "A random and a fixed number", quote: "A random and a fixed number.", locus: Results, central: true}
    quantities:
      - name: rate
        published: {value: 5.0, provenance: printed}
        reproduced: {used: {analysis: summary, output: random}, over: seed}
      - name: level
        published: {value: 2.0, provenance: printed}
        reproduced: {used: {analysis: summary, output: fixed}}
      - name: fed
        published: {value: 7.0, provenance: printed}
        reproduced: {used: {analysis: summary, output: inherited}}
      - name: duration
        published: {value: 9.0, provenance: printed}
        reproduced: {used: {analysis: summary, output: time}}
      - name: searched
        published: {value: 2.0, provenance: printed}
        reproduced: {used: {analysis: summary, output: fixed}}
        varies_with: draws
      - name: settled
        published: {value: 7.0, provenance: printed}
        reproduced: {used: {analysis: summary, output: inherited}}
        varies_with: nothing
"""


def test_a_pair_states_the_spread_of_repeated_runs_and_what_a_second_run_changes(tmp_path):
    """The spread is read beside the number, and whether the number is random follows from the recipe, output by output, unless its quantity states it."""
    spec = tmp_path / "repeated.yaml"
    spec.write_text(REPEATED, encoding="utf-8")
    results = study_path("results", root=tmp_path)
    _write(
        results,
        "summary",
        {
            "random": xr.DataArray([4.0, 5.0, 6.0], dims=["seed"]),
            "fixed": xr.DataArray(2.0),
            "inherited": xr.DataArray(7.0),
            "time": xr.DataArray(8.0),
        },
    )
    rows, *_ = T.pairs(tvbo.SimulationStudy.from_file(str(spec)), results)
    assert {row["quantity"]: row["varies_with"] for row in rows} == {
        "rate": "draws",
        "level": "nothing",
        "fed": "draws",
        "duration": "machine",
        "searched": "draws",
        "settled": "nothing",
    }
    assert [row["spread"] for row in rows][0] == 1.0
    assert np.isnan([row["spread"] for row in rows][1:]).all()


DRAWS = """\
title: What a second run changes
label: draws
key: draws
experiments:
  - id: 1
    dynamics: &model {name: M, parameters: {tau: {value: 3.0}}, state_variables: {x: {equation: {rhs: -x/tau}}}}
  - id: 2
    dynamics: *model
    integration: {noise: {parameters: {sigma: {value: 0.0}}}}
    explorations:
      amplitudes: {space: [{parameter: noise.sigma, explored_values: [0.0, 0.1]}]}
  - id: 3
    dynamics: {name: M, state_variables: {x: {equation: {rhs: -x}, noise: {additive: true}}}}
  - id: 4
    dynamics: {name: M, state_variables: {x: {equation: {rhs: -x}, noise: {parameters: {sigma: {value: 0.1}}}}}}
  - id: 5
    dynamics: {name: M, state_variables: {x: {equation: {rhs: "-x + sample_normal(key, 0, 1)"}}}}
  - id: 6
    dynamics: {name: M, state_variables: {x: {equation: {rhs: -x}, noise: {parameters: {sigma: {value: 0.1}}}}}}
    observations:
      solved: {source: [x], analysis: {type: covariance}}
      fit: {source: [solved, network.observations.fc], pipeline: [{equation: {rhs: "pearson(solved, fc)"}}]}
      mixed: {source: [solved, x], pipeline: [{equation: {rhs: "pearson(solved, x)"}}]}
      x: {source: [x]}
  - id: 7
    dynamics: *model
    functions: {jitter: {arguments: {c: {}}, equation: {rhs: "c + sample_normal(key, 0, 1)"}}}
    observations:
      solved: {source: [x], analysis: {type: covariance}}
      jittered: {source: [solved], pipeline: [{function: jitter}]}
analyses:
  - name: pick
    equation: {rhs: "argmax(noisy, node)"}
    arguments: {noisy: {used: {experiment: 4, output: x}}}
  - name: tested
    arguments:
      steady: {used: {experiment: 1, output: x}}
      seed: {value: 0}
    procedure:
      output:
        level: {equation: {rhs: mean(steady)}}
        chance: {equation: {rhs: steady * seed}}
"""


@pytest.mark.parametrize(
    ("read", "changes"),
    [
        ({"experiment": 1, "output": "x"}, "nothing"),
        ({"experiment": 2, "output": "x"}, "draws"),
        ({"experiment": 3, "output": "x"}, "nothing"),
        ({"experiment": 1, "output": "x", "sel": {"node": {"used": {"analysis": "pick", "output": "pick"}}}}, "draws"),
        ({"analysis": "tested", "output": "level"}, "nothing"),
        ({"analysis": "tested", "output": "chance"}, "draws"),
        ({"experiment": 5, "output": "x"}, "draws"),
        ({"experiment": 6, "output": "solved"}, "nothing"),
        ({"experiment": 6, "output": "observation__fit"}, "nothing"),
        ({"experiment": 6, "output": "mixed"}, "draws"),
        ({"experiment": 7, "output": "jittered"}, "draws"),
        ({"experiment": 6, "output": "x"}, "draws"),
        ({"iri": "tvbo:exp/Draws2026/exp-4", "output": "x"}, "draws"),
        ({"iri": "tvbo:ana/Draws2026/pick"}, "draws"),
        ({"iri": "tvbo:exp/Other2020/exp-4", "output": "x"}, ""),
        ({"iri": "tvbo:ana/Other2020/pick"}, ""),
    ],
    ids=[
        "no noise",
        "swept amplitude",
        "no amplitude",
        "picked label",
        "fixed output",
        "seeded output",
        "sampler in an equation",
        "solved from the linearised model",
        "computed from what is solved",
        "computed from what is solved and simulated",
        "solved and passed to a function that draws",
        "simulated beside what is solved",
        "own experiment by iri",
        "own analysis by iri",
        "experiment of another study",
        "analysis of another study",
    ],
)
def test_what_a_second_run_changes_follows_from_what_the_number_is_computed_by(tmp_path, read, changes):
    """Empty for a source of another study, whose recipe is not this one's."""
    spec = tmp_path / "Draws2026" / "Draws2026.yaml"
    spec.parent.mkdir()
    (spec.parent / "dataset_description.json").write_text('{"Name": "Draws", "BIDSVersion": "1.10.1", "DatasetType": "study"}')
    spec.write_text(DRAWS, encoding="utf-8")
    assert T.varies_with(tvbo.SimulationStudy.from_file(str(spec)), DataRef(**read)) == changes


def test_a_target_without_a_claim_is_refused_at_load(tmp_path):
    spec = tmp_path / "s.yaml"
    spec.write_text(
        yaml.safe_dump({"title": "s", "label": "s", "key": "s", "targets": [{"id": "T1", "claim": {"quote": "x"}}]})
    )
    with pytest.raises(Exception, match="statement"):
        tvbo.SimulationStudy.from_file(str(spec))


def test_a_test_is_evaluated_on_both_sides(toy):
    """The published Source Data minimum (0.8) fails the "every model faster" criterion that our 3.0 passes, so the criterion shows as one the paper's own numbers do not meet; the criterion that pins `published(...)` is evaluated once."""
    study, results = toy
    rows = _by_target(T.score(study, results))
    assert rows["T2"]["published_status"] == T.NOT_REPLICATED
    assert rows["T2"]["published_detail"] == "smallest ratio = 0.8 [gt 1]: fails"
    assert rows["T1"]["published_status"] == ""


def test_a_failing_test_refutes_the_claim(toy):
    study, results = toy
    _couplings(results, constrained=0.1)
    row = _by_target(T.score(study, results))["T3"]
    assert row["status"] == T.NOT_REPLICATED and row["detail"].endswith("[gt 0.5]: fails")


@pytest.mark.parametrize(("data", "value"), [(np.nan, "x"), (1.0, "x / 0"), (-1.0, "x / 0"), (1.0e300, "x * 1e300")])
def test_a_non_finite_reading_decides_nothing(tmp_path, data, value):
    """NaN and both infinities hold no relation, so `x / 0 > 0` neither passes nor fails."""
    for op in ("gt", "lt"):
        study, results = _one(tmp_path, value, op=op, bound=0, data=data, label="x")
        row = T.score(study, results)[0]
        assert row["status"] == T.NOT_TESTED
        assert row["detail"].endswith(f"[{op} 0]: non-finite reading")


def test_a_test_reads_the_experiments_behind_its_reproduced_numbers(tmp_path):
    """Followed through the analyses, output by output: a test of the fixed output needs neither the noisy experiment nor the one that is fed by it."""
    spec = tmp_path / "repeated.yaml"
    test = "    tests: [{{value: {}, criteria: [{{op: gt, bound: 0, basis: b}}], rationale: r}}]\n"
    for quantity, read in (("rate", ["1", "2"]), ("level", ["2"]), ("fed", ["1", "3"])):
        spec.write_text(REPEATED + test.format(quantity), encoding="utf-8")
        assert T.tested_experiments(tvbo.SimulationStudy.from_file(str(spec))) == {"T1": read}


def test_a_target_reading_an_output_its_analysis_lacks_is_not_tested_and_the_run_holds(tmp_path):
    from tvbo.run.study.run import run_study

    spec = tmp_path / "run.yaml"
    spec.write_text(RUN.replace("BOUND", "1").replace("output: halve}", "output: nothing}"), encoding="utf-8")
    assert run_study(tvbo.SimulationStudy.from_file(str(spec)), str(spec), figures=False)
    with xr.open_dataset(T_path(study_path("results", root=tmp_path), T.SCORECARD_NAME), engine="h5netcdf") as ds:
        assert str(ds["observation__status"].values[0]) == T.NOT_TESTED
        assert str(ds["observation__detail"].values[0]).startswith("cannot be evaluated: ana-halve:nothing")


def _runs(tmp_path, values, **published):
    """The study ``_one`` builds with its quantity read ``over`` the runs *values*, beside a published side."""
    study, results = _one(tmp_path, "x", op="gt", bound=0)
    _write(results, "a", {"x": xr.DataArray(np.asarray(values, dtype=float), dims=["seed"])})
    quantity = study.targets[0].quantities[0]
    quantity.reproduced.over = "seed"
    quantity.published = tvbo.specify.datamodel.PublishedValue(provenance="printed", **published)
    return study, results


def test_a_single_run_has_no_spread_and_is_reported(tmp_path):
    study, results = _runs(tmp_path, [4.0], value=4.0, runs=1)
    rows, _, _, unreadable = T.pairs(study, results)
    assert "a single run" in unreadable["x"] and not rows


def test_a_reading_over_runs_is_their_mean_and_varies_along_nothing_else(tmp_path):
    study, results = _runs(tmp_path, [1.0, 2.0, 6.0], value=3.0, runs=3)
    assert T.score(study, results)[0]["value"] == 3.0
    _write(results, "a", {"x": xr.DataArray(np.ones((3, 2)), dims=["seed", "node"])})
    row = T.score(study, results)[0]
    assert row["status"] == T.NOT_TESTED and "not along the runs 'seed' alone" in row["detail"]


@pytest.mark.parametrize(
    ("interval", "criteria", "verdict"),
    [
        ((1.3, 2.0), [("gt", 1.2)], T.REPLICATED),
        ((0.9, 2.0), [("gt", 1.2)], T.INCONCLUSIVE),
        ((0.5, 1.1), [("gt", 1.2)], T.NOT_REPLICATED),
        ((8.5, 12.5), [("ge", 8), ("le", 13)], T.REPLICATED),
        ((8.5, 13.5), [("ge", 8), ("le", 13)], T.INCONCLUSIVE),
        ((14.0, 15.0), [("ge", 8), ("le", 13)], T.NOT_REPLICATED),
    ],
)
def test_a_criterion_is_decided_only_when_the_whole_interval_lies_on_one_side(tmp_path, interval, criteria, verdict):
    """All criteria of a test must hold, one violated refutes the claim, and an interval that contains a bound decides nothing."""
    study, results = _one(tmp_path, "x", data=sum(interval) / 2)
    test = study.targets[0].tests[0]
    test.lower, test.upper = (str(v) for v in interval)
    test.criteria = [tvbo.specify.datamodel.Criterion(op=op, bound=str(bound), basis="the claim") for op, bound in criteria]
    assert T.score(study, results)[0]["status"] == verdict


@pytest.mark.parametrize("edit", [{"lower": "0 / 0", "upper": "0 / 0"}, {"bound": "1 / 0"}], ids=["bounds", "criterion"])
def test_a_claim_with_a_number_that_is_not_finite_is_not_tested(tmp_path, edit):
    """Nothing was measured to be uncertain, so the claim is not inconclusive, although the value itself is finite."""
    study, results = _one(tmp_path, "x", data=0.5)
    test = study.targets[0].tests[0]
    test.lower, test.upper = edit.get("lower"), edit.get("upper")
    test.criteria[0].bound = edit.get("bound", 1)
    row = T.score(study, results)[0]
    assert row["status"] == T.NOT_TESTED and "non-finite reading" in row["detail"]


def test_an_interval_states_both_ends(tmp_path):
    study, _ = _one(tmp_path, "x")
    study.targets[0].tests[0].lower = "x"
    with pytest.raises(ValueError, match="`lower` and `upper` together or neither"):
        T.check(study)


def test_a_claim_without_a_test_is_not_tested(tmp_path):
    study, results = _one(tmp_path, "x", data=0.0)
    study.targets[0].tests = []
    row = T.score(study, results)[0]
    assert (row["status"], row["detail"]) == (T.NOT_TESTED, "no test declared")


def test_the_prediction_range_holds_the_stated_share_of_new_means():
    """Of many pairs of studies drawn from one distribution, 95 % of the second study's means fall into the range the first study's runs give."""
    rng = np.random.default_rng(0)
    inside = 0
    for _ in range(4000):
        low, high = T.prediction_range(rng.normal(size=20), 5)
        inside += low <= rng.normal(size=5).mean() <= high
    assert inside / 4000 == pytest.approx(T.CONFIDENCE, abs=0.012)


@pytest.mark.parametrize(
    ("published", "inside"),
    [
        ({"value": 5.0, "runs": 3}, True),
        ({"value": 9.0, "runs": 3}, False),
        ({"value": 5.0}, None),
    ],
)
def test_a_printed_number_is_set_beside_the_range_our_runs_predict(tmp_path, published, inside):
    study, results = _runs(tmp_path, [4.8, 5.0, 5.2, 5.0], **published)
    row = T.evaluate(study, results)[2][0]
    assert row["inside"] is inside and row["reproduced"] == pytest.approx(5.0)
    if inside is not None:
        assert (row["low"], row["high"]) == pytest.approx(T.prediction_range([4.8, 5.0, 5.2, 5.0], 3))


@pytest.mark.parametrize(
    ("value", "ours", "inside"),
    [
        (0.56, 0.5649, True),
        (0.56, 0.566, False),
        (60, 60.4, True),
        (60, 61, False),
        (2e6, 2.1e6, False),
        (1234567, 1234569, False),
    ],
)
def test_a_number_without_chance_agrees_within_its_rounding(tmp_path, value, ours, inside):
    study, results = _one(tmp_path, "x", data=ours)
    study.targets[0].quantities[0].published = tvbo.specify.datamodel.PublishedValue(value=value, provenance="printed")
    assert T.evaluate(study, results)[2][0]["inside"] is inside


def test_a_number_of_another_study_is_not_taken_to_be_without_chance(tmp_path, monkeypatch):
    study, results = _one(tmp_path, "x", data=0.7)
    study.targets[0].quantities[0].published = tvbo.specify.datamodel.PublishedValue(value=0.5, provenance="printed")
    monkeypatch.setattr(T, "varies_with", lambda study, ref: "")
    assert T.evaluate(study, results)[2][0]["inside"] is None


def test_an_experiment_behind_a_published_side_alone_is_not_a_tested_one(tmp_path):
    study, _ = _one(tmp_path, "x", bound="published(y)")
    study.experiments = [tvbo.specify.datamodel.SimulationExperiment(id=1)]
    study.targets[0].quantities.append(
        tvbo.specify.datamodel.TargetQuantity(
            name="y",
            published={"value": 1.0, "provenance": "printed"},
            reproduced={"used": {"experiment": 1, "output": "x"}, "reduce": "max"},
        )
    )
    assert T.tested_experiments(study) == {"X1": []}


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda s: setattr(s.targets[0], "divergences", ["D9"]), "target T1: no divergence is declared as 'D9'"),
        (
            lambda s: setattr(
                s,
                "original_findings",
                [tvbo.specify.datamodel.OriginalFinding(id="F1", label="f", locus="p", description="d", targets=["T9"])],
            ),
            "finding F1: no target is declared as 'T9'",
        ),
    ],
)
def test_an_id_nothing_declares_is_refused(toy, edit, message):
    study, _ = toy
    edit(study)
    with pytest.raises(ValueError, match=message):
        T.check(study)


@pytest.mark.parametrize(
    ("criteria", "asks"),
    [
        ([("gt", 0)], "direction"),
        ([("le", 0.05)], "threshold"),
        ([("ge", "2 * a")], "threshold"),
        ([("gt", 0), ("le", 0.5)], "range"),
        ([("eq", 3)], "count"),
    ],
)
def test_the_type_of_a_test_follows_from_its_criteria(criteria, asks):
    test = SimpleNamespace(criteria=[SimpleNamespace(op=op, bound=bound) for op, bound in criteria])
    assert T.asked_for(test) == asks
