"""A ``used:`` reference reads the published side of a target quantity by its name (``DataRef.quantity``), so the numbers a paper prints are declared once, in ``targets:``, and an analysis reads them from there."""

import numpy as np
import pytest
import xarray as xr

import tvbo
from tvbo.run.analysis.order import dependencies, dependents_of, schedule
from tvbo.specify.datamodel import DataRef
from tvbo.specify.sources.containers import analysis_container_path
from tvbo.specify.sources.dataref import resolve_dataref
from tvbo.specify.sources.study_layout import study_path

STUDY = """\
title: Speedups
label: speedups
key: speedups
experiments: []
analyses:
  - name: measured
    execution: {backend: tvboptim}
    equation: {rhs: "x * 2"}
    arguments:
      x: {value: 3.0}
  - name: printed
    execution: {backend: tvboptim}
    equation: {rhs: "speedups"}
    arguments:
      speedups:
        stack:
          dims: [n, mode]
          entries:
            - {labels: {n: 100, mode: rate}, used: {quantity: speedup_rate_100}}
            - {labels: {n: 100, mode: bold}, used: {quantity: speedup_bold_100}}
            - {labels: {n: 200, mode: rate}, used: {quantity: speedup_rate_200}}
            - {labels: {n: 200, mode: bold}, used: {quantity: speedup_released}}
targets:
  - id: S6
    label: The speedups Table S6 prints
    claim: {statement: the number is printed}
    quantities:
      - {name: speedup_rate_100, unit: x, published: {value: 12.5, provenance: printed, locus: Table S6}}
      - {name: speedup_bold_100, unit: x, published: {value: 8.0, provenance: printed, locus: Table S6}}
      - {name: speedup_rate_200, unit: x, published: {value: 20.0, provenance: printed, locus: Table S6}}
      - name: speedup_released
        unit: x
        published: {used: {analysis: measured, output: measured}, provenance: released_array, locus: Source Data}
      - {name: unprinted, reproduced: {used: {analysis: measured, output: measured}}}
"""


def _study(tmp_path, text=STUDY):
    spec = tmp_path / "speedups.yaml"
    spec.write_text(text, encoding="utf-8")
    return tvbo.SimulationStudy.from_file(str(spec)), spec


def test_a_stack_of_quantities_builds_the_labelled_table_the_targets_print(tmp_path):
    """Three literals and one reading of a released container, stacked by network size and output mode."""
    from tvbo.run.study.run import run_study

    study, spec = _study(tmp_path)
    assert run_study(study, str(spec), figures=False)
    path = analysis_container_path(study_path("results", root=tmp_path), "printed")
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        table = ds["observation__printed"].load()
    assert table.dims == ("n", "mode")
    np.testing.assert_array_equal(table.sel(n=[100, 200], mode=["rate", "bold"]).values, [[12.5, 8.0], [20.0, 6.0]])


def test_a_literal_reads_as_a_0d_array_in_the_quantitys_unit(tmp_path):
    study, _ = _study(tmp_path)
    value = resolve_dataref(DataRef(quantity="speedup_rate_100"), targets=study.targets)
    assert value.ndim == 0 and float(value) == 12.5 and value.attrs["units"] == "x"


def test_a_literal_quantity_orders_no_run_and_a_read_one_orders_what_its_reading_reads(tmp_path):
    """Of the four quantities `printed` stacks, three are literals and one reads the analysis `measured`."""
    study, _ = _study(tmp_path)
    printed = next(a for a in study.analyses if a.name == "printed")
    assert dependencies(printed, targets=study.targets) == {"experiments": set(), "analyses": {"measured"}}


READER = """\
title: Reader
label: reader
key: reader
experiments: []
analyses:
  - name: reader
    execution: {backend: tvboptim}
    equation: {rhs: "q + 1"}
    arguments:
      q: {used: {quantity: q}}
  - name: late
    execution: {backend: tvboptim}
    equation: {rhs: "x * 2"}
    arguments:
      x: {value: 3.0}
targets:
  - id: T
    label: The one number the reader reads
    claim: {statement: the number is printed}
    quantities:
      - {name: q, published: {used: READING, provenance: released_array, locus: Source Data}}
"""
"""A study whose analysis `reader` reads the quantity `q`, whose published side reads READING, beside an analysis `late` declared after it."""

READINGS = {
    "experiment": (
        "{experiment: 3, output: observation__fc}",
        {"experiments": {"3"}, "analyses": set()},
        (["late"], ["reader"]),
    ),
    "later-analysis": (
        "{analysis: late, output: late}",
        {"experiments": set(), "analyses": {"late"}},
        (["late", "reader"], []),
    ),
}


@pytest.mark.parametrize("case", READINGS)
def test_a_quantity_orders_the_runs_its_published_side_reads_and_goes_stale_with_them(tmp_path, case):
    """The reading's experiment or analysis is an edge of `reader`'s: it runs after it, and a rerun of it marks `reader` for a rerun too."""
    reading, edges, stages = READINGS[case]
    study, _ = _study(tmp_path, READER.replace("READING", reading))
    reader = study.analyses[0]
    assert dependencies(reader, targets=study.targets) == edges
    assert tuple([a.name for a in stage] for stage in schedule(study.analyses, targets=study.targets)) == stages
    rerun = dependents_of(
        study.analyses, experiments=edges["experiments"], changed_analyses=edges["analyses"], targets=study.targets
    )
    assert "reader" in rerun


def test_a_literal_quantity_of_a_target_with_a_declared_status_loads_orders_nothing_and_reads(tmp_path):
    """S6 is out of scope and every quantity `printed` stacks prints its number, so the study loads, `printed` runs after nothing, and the literals still read."""
    study, _ = _study(
        tmp_path,
        STUDY.replace(
            "    claim: {statement: the number is printed}\n",
            "    claim: {statement: the number is printed}\n    status: out\n    reason: not attempted\n",
        ).replace(
            "published: {used: {analysis: measured, output: measured}, provenance: released_array,",
            "published: {value: 6.0, provenance: printed,",
        ),
    )
    printed = next(a for a in study.analyses if a.name == "printed")
    assert dependencies(printed, targets=study.targets) == {"experiments": set(), "analyses": set()}
    assert dependents_of(study.analyses, changed_analyses={"measured"}, targets=study.targets) == ["measured"]
    assert float(resolve_dataref(DataRef(quantity="speedup_released"), targets=study.targets)) == 6.0


def test_a_quantity_read_from_an_analysis_declared_after_its_reader_runs_after_it(tmp_path):
    from tvbo.run.study.run import run_study

    study, spec = _study(tmp_path, READER.replace("READING", READINGS["later-analysis"][0]))
    assert run_study(study, str(spec), figures=False)
    with xr.open_dataset(analysis_container_path(study_path("results", root=tmp_path), "reader"), engine="h5netcdf") as ds:
        assert float(ds["observation__reader"]) == 3.0 * 2 + 1


def test_a_reader_not_handed_the_targets_refuses_a_quantity_by_name():
    with pytest.raises(
        ValueError, match="target quantity 'speedup_rate_100', which only an argument of a study's analysis reads"
    ):
        resolve_dataref(DataRef(quantity="speedup_rate_100"))


@pytest.mark.parametrize(
    "written, edited, message",
    [
        ("{quantity: speedup_rate_100}", "{quantity: speedup_rate_1000}", "'speedup_rate_1000', which is no quantity"),
        ("{quantity: speedup_bold_100}", "{quantity: unprinted}", "'unprinted', which has no published side"),
        ("{quantity: speedup_rate_200}", "{quantity: speedup_rate_200, output: speedup}", "declares `output`"),
        ("published: {value: 8.0,", "published: {used: {quantity: speedup_rate_100}, value: 8.0,", "a target's reading"),
        (
            "    claim: {statement: the number is printed}\n",
            "    claim: {statement: the number is printed}\n    status: out\n    reason: not attempted\n",
            "'speedup_released' of target S6, which declares status 'out'",
        ),
    ],
    ids=["no-quantity", "no-published-side", "another-slot", "target-reading", "declared-status"],
)
def test_a_reference_to_a_quantity_that_cannot_be_read_is_refused_at_load(tmp_path, written, edited, message):
    with pytest.raises(ValueError, match=message):
        _study(tmp_path, STUDY.replace(written, edited, 1))


def test_editing_a_published_number_marks_the_analysis_reading_it_stale(tmp_path):
    from tvbo.run.study.manifest import stale_or_missing_analyses
    from tvbo.run.study.run import run_study

    study, spec = _study(tmp_path)
    assert run_study(study, str(spec), figures=False)
    results = study_path("results", root=tmp_path)
    assert stale_or_missing_analyses(study, results, spec, missing=False) == []
    edited, spec = _study(tmp_path, STUDY.replace("value: 12.5", "value: 13.0"))
    assert [p for p in stale_or_missing_analyses(edited, results, spec, missing=False) if p.startswith("printed")] == [
        "printed: its source quantity speedup_rate_100 changed since its container was written (not re-run since)"
    ]
