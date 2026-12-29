"""The content checks of ``tvbo validate study`` (:mod:`tvbo.report.checks.study`): one failing study per check, and the clean case beside it."""

from __future__ import annotations

import re
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml
from typer.testing import CliRunner

from tvbo.cli import app
from tvbo.report.checks import study as checks
from tvbo.run.analysis.container import container_path
from tvbo.run.analysis.execute import run_analysis
from tvbo.run.analysis.replication import pairs_payload
from tvbo.specify.sources.result_records import sidecar_path

RECIPE = """\
tvbo_class: tvbo:SimulationStudy
citekey: Toy2000
title: A study the checks are run on
experiments:
  - id: 1
    dynamics: {iri: tvbo:models/Generic2dOscillator}
    functions:
      after_skip:
        source_code: "data[skip:]"
        arguments: {data: {}, skip: {value: 2}}
    observations:
      tail:
        source: [V]
        pipeline:
          - {name: bare, callable: {name: jnp.mean}}
          - {name: declared, callable: {name: after_skip}}
analyses:
  - name: source
    callable: {module: tvbo.run.analysis.statistics.grids, name: at_optimum}
    arguments: {score: {value: 1}, value: {value: 1}, direction: {value: max}}
  - name: reads_present
    callable: {module: numpy, name: mean}
    arguments: {x: {used: {analysis: source, output: present}}}
  - name: reads_absent
    callable: {module: tvboptim.observations.observation, name: compute_fc}
    arguments: {timeseries: {used: {analysis: source, output: absent}}}
  - name: reads_undeclared
    callable: {module: toy_module, name: reduce}
    arguments: {x: {used: {experiment: 99, output: V}}}
  - name: reads_unrun
    callable: {module: tvbo.run.analysis.statistics.grids, name: at_optimum}
    arguments: {score: {used: {experiment: 1, output: V}}, value: {value: 1}, direction: {value: max}}
  - name: replication_pairs
    callable: {module: tvbo.run.analysis.statistics.grids, name: at_optimum}
    arguments: {score: {value: 1}, value: {value: 1}, direction: {value: max}}
figures:
  - name: fig-1_desc-toy
    reference_image: sourcedata/original_study/img/fig_01.png
    layout: a
    panels: {a: {kind: cartesian}}
"""


@pytest.fixture(scope="module")
def scaffold_template(tmp_path_factory):
    """A fresh `tvbo study init` replication study, made once and copied per test."""
    base = tmp_path_factory.mktemp("scaffold")
    result = CliRunner().invoke(app, ["study", "init", "Demo1999", "--in", str(base), "-t", "replication"])
    assert result.exit_code == 0, result.output
    return base / "Demo1999"


@pytest.fixture
def scaffold(scaffold_template, tmp_path):
    return Path(shutil.copytree(scaffold_template, tmp_path / "Demo1999", symlinks=True))


@pytest.fixture
def toy(tmp_path):
    """The study of :data:`RECIPE`, its `source` analysis run with one variable, `present`."""
    root = tmp_path / "Toy2000"
    root.mkdir()
    (root / "Toy2000.yaml").write_text(RECIPE)
    results = root / "derivatives" / "tvbo"
    results.mkdir(parents=True)
    xr.Dataset({"observation__present": ("x", np.arange(3.0))}).to_netcdf(container_path("source", results), engine="h5netcdf")
    return root


def _load(root: Path):
    from tvbo import SimulationStudy

    return SimulationStudy.from_file(root / f"{root.name}.yaml")


def test_a_fresh_scaffold_passes_every_check_and_is_native(scaffold):
    """What `tvbo study init` writes passes the content checks and `--native`, its placeholder in `code/` included."""
    result = CliRunner().invoke(app, ["validate", "study", str(scaffold), "--native"])
    assert result.exit_code == 0, result.output
    assert "tvbo-native" in result.output


def test_a_fragment_the_recipe_never_reaches_is_reported(tmp_path):
    """A fragment is reached by `!include` (plain or merged) or named as a path by a reached file; anything else under `spec/` is dead."""
    (tmp_path / "spec").mkdir()
    (tmp_path / "Toy.yaml").write_text(
        "experiments:\n  - !include spec/exp-1_experiment.yaml\nbase:\n  <<: !include spec/merged.yaml\n"
    )
    (tmp_path / "spec/exp-1_experiment.yaml").write_text(
        "network: spec/atlas-x_network.yaml\n# !include spec/commented.yaml\n"
    )
    for name in ("merged.yaml", "atlas-x_network.yaml", "commented.yaml", "ana-orphan_analysis.yaml"):
        (tmp_path / "spec" / name).write_text("a: 1\n")
    assert checks.unreferenced_fragments(tmp_path / "Toy.yaml", tmp_path) == [
        "spec/ana-orphan_analysis.yaml: not referenced by Toy.yaml",
        "spec/commented.yaml: not referenced by Toy.yaml",
    ]


def test_a_binding_must_name_what_the_study_declares_and_the_container_holds(toy):
    """An undeclared experiment and an output the container lacks are problems; a container not produced yet waits."""
    problems, read, waiting = checks.binding_problems(_load(toy), toy / "derivatives" / "tvbo")
    assert read == 2 and waiting == 1
    assert len(problems) == 2
    assert "reads_undeclared" in problems[1] and "experiment 99" in problems[1] and "does not declare" in problems[1]
    assert "reads_absent" in problems[0] and "'absent'" in problems[0]


def test_a_container_written_from_another_declaration_is_stale_and_an_unrun_one_is_not(toy):
    """Freshness is by the digest the container's sidecar records; a container that was never written is not a staleness problem."""
    results = toy / "derivatives" / "tvbo"
    study = _load(toy)
    assert checks.stale_analyses(study, results) == []
    sidecar_path(container_path("source", results)).write_text(yaml.safe_dump({"declaration_digest": "0000000000000000"}))
    assert checks.stale_analyses(study, results) == [
        "source: analysis declaration changed since its container was written (edited but not re-run)"
    ]


def test_a_declared_reference_image_must_exist(toy):
    study = _load(toy)
    recipe = toy / "Toy2000.yaml"
    assert checks.missing_reference_images(study, recipe) == [
        "figure fig-1_desc-toy: reference_image sourcedata/original_study/img/fig_01.png does not exist"
    ]
    image = toy / "sourcedata/original_study/img/fig_01.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"\x89PNG")
    assert checks.missing_reference_images(study, recipe) == []


@pytest.mark.parametrize(
    ("item", "problem"),
    [
        ("Fig. 1a", None),
        ("Figure 1, figure supplement 2", None),
        ("Fig. 2", "figure fig-1_desc-toy: published_item names 'Fig. 2', and the figure's name reads as Figure 1"),
        ("S1 Fig", "figure fig-1_desc-toy: published_item names 'S1 Fig', and the figure's name reads as Figure 1"),
    ],
)
def test_a_published_item_agrees_with_the_number_in_the_figures_name(toy, item, problem):
    from tvbo.specify.datamodel import PublishedItem

    study = _load(toy)
    assert checks.published_item_problems(study) == []
    study.figures[0].published_item = PublishedItem(reference="Toy2000", item=item)
    assert checks.published_item_problems(study) == ([problem] if problem else [])


def test_a_typed_display_equation_is_reported_and_a_rendered_one_is_not(tmp_path):
    report = tmp_path / "report.qmd"
    report.write_text(
        textwrap.dedent("""\
        Intro.

        $$ x = y $$

        ```{python}
        print("$$ rendered $$")
        ```
        """)
    )
    assert checks.typed_equations([report], tmp_path) == ["report.qmd:3: hand-written display equation $$x = y$$"]


def test_self_history_is_reported_in_reader_documents_but_not_in_the_notes(scaffold):
    """Whole drafting phrases are matched in the recipe, the READMEs, the fragments and the report sources, never a generic word a scientific statement uses; the study's own notes are not read."""
    recipe = scaffold / "Demo1999.yaml"
    (scaffold / "README.md").write_text(
        "# Demo\n\nAn earlier version of this report used 20 samples.\n"
        "The optimum is no longer above the table, and previously known saddles stand.\n"
    )
    notes = scaffold / "docs" / "notes"
    notes.mkdir(parents=True, exist_ok=True)
    (notes / "log.md").write_text("We first tried a longer window.\n")
    documents = checks.reader_documents(scaffold, recipe)
    assert notes / "log.md" not in documents
    assert checks.self_history(documents, scaffold) == ["README.md:3: narrates its own history ('earlier version')"]


def test_a_pairs_container_must_keep_the_contract(toy):
    results = toy / "derivatives" / "tvbo"
    study = _load(toy)
    path = container_path("replication_pairs", results)
    assert checks.pairs_problems(study, results) == []  # declared, not run
    xr.Dataset({"observation__quantity": ("i", ["a"])}).to_netcdf(path, engine="h5netcdf")
    (problem,) = checks.pairs_problems(study, results)
    assert "published" in problem and "join_sound" in problem
    row = {
        "quantity": "a",
        "published": 1.0,
        "reproduced": 1.0,
        "kind": "configured",
        "published_provenance": "printed",
        "join_sound": True,
    }
    payload = {f"observation__{k}": ("i", np.asarray(v)) for k, v in pairs_payload([row]).items()}
    xr.Dataset(payload).to_netcdf(path, engine="h5netcdf", mode="w")
    assert checks.pairs_problems(study, results) == []


def test_native_names_every_kind_of_custom_code(toy):
    """source_code, a study callable, a library callable (`tvboptim` is not `tvbo`; a callable without a module is one unless it names a function the study declares), a code file and a declared code_source; tvbo's own callables pass."""
    code = toy / "code"
    code.mkdir()
    (code / "toy_module.py").write_text("def reduce(x):\n    return x\n")
    (code / ".gitkeep").write_text("")
    findings = checks.non_native(_load(toy), toy)
    assert findings == [
        "code/toy_module.py: a file in the study's code directory",
        "library callable jnp.mean: 1 use(s), first at study.experiments[1].observations[tail].pipeline[bare].callable",
        "library callable numpy.mean: 1 use(s), first at study.analyses[reads_present].callable",
        "library callable tvboptim.observations.observation.compute_fc: 1 use(s), first at study.analyses[reads_absent].callable",
        "source_code in after_skip: 1 use(s), first at study.experiments[1].functions[after_skip]",
        "study callable toy_module.reduce: 1 use(s), first at study.analyses[reads_undeclared].callable",
    ]
    (toy / "Toy2000.yaml").write_text(RECIPE + "code_source: {path: code}\n")
    assert checks.non_native(_load(toy), toy)[0] == "the study declares a code_source"


def test_native_is_a_gate_only_when_asked(scaffold):
    """A file in `code/` fails `--native` and nothing else."""
    (scaffold / "code" / "helpers.py").write_text("X = 1\n")
    assert CliRunner().invoke(app, ["validate", "study", str(scaffold)]).exit_code == 0
    result = CliRunner().invoke(app, ["validate", "study", str(scaffold), "--native"])
    assert result.exit_code != 0
    assert "not native: code/helpers.py: a file in the study's code directory" in result.output


def _with_analyses(root: Path, analyses: str):
    """The study at *root* with the *analyses*, YAML list entries, declared after its own."""
    recipe = root / f"{root.name}.yaml"
    recipe.write_text(recipe.read_text().replace("figures:", f"{textwrap.indent(textwrap.dedent(analyses), '  ')}figures:"))
    return _load(root)


def test_a_binding_inside_a_stacked_argument_is_checked(toy):
    """Every DataRef an argument reads is checked, the entries of a ``stack`` with its ``used`` (:func:`tvbo.specify.elaboration.analyses.argument_refs`), and the stack is read as the run reads it, its error naming the output its entry lacks."""
    study = _with_analyses(
        toy,
        """\
          - name: reads_stacked
            callable: {module: numpy, name: mean}
            arguments:
              a:
                stack:
                  dims: [k]
                  entries:
                    - {labels: {k: {value: a}}, used: {analysis: source, output: present}}
                    - {labels: {k: {value: b}}, used: {analysis: source, output: stacked_absent}}
        """,
    )
    problems, read, waiting = checks.binding_problems(study, toy / "derivatives" / "tvbo")
    assert (len(problems), read, waiting) == (3, 4, 1)
    assert problems[2].startswith("analysis reads_stacked, argument a: cannot be read as its run reads it (KeyError: ")
    assert "'stacked_absent'" in problems[2]


def test_a_label_reference_is_checked_as_the_reference_it_labels(toy):
    """A `sel` label read from a reference must name what the study declares, and waits for a container not on disk, as the reference it labels does; a label that cannot be read is one listed problem, not a crash."""
    results = toy / "derivatives" / "tvbo"
    container_path("replication_pairs", results).write_bytes(b"no container")
    labelled = "".join(
        f"- name: labelled_by_{source}\n"
        "  callable: {module: numpy, name: mean}\n"
        f"  arguments: {{a: {{used: {{analysis: source, output: present, sel: {{x: {{used: {{analysis: {source}, output: pick}}}}}}}}}}}}\n"
        for source in ("nowhere", "reads_unrun", "replication_pairs")
    )
    problems, read, waiting = checks.binding_problems(_with_analyses(toy, labelled), results)
    assert (len(problems), read, waiting) == (4, 3, 2)
    assert (
        "analysis labelled_by_nowhere, argument a: reads analysis 'nowhere', which the study does not declare" in problems[2]
    )
    assert problems[3].startswith(
        "analysis labelled_by_replication_pairs, argument a: cannot be read as its run reads it (OSError: "
    )


def test_a_transform_of_the_figures_modules_is_registered_before_an_argument_is_read(toy, monkeypatch):
    """An argument whose `used:` names a transform that a figure's `code_modules` module registers passes, as its run does, which imports those modules first."""
    from tvbo.specify.sources.array_transforms import TRANSFORMS

    monkeypatch.setitem(TRANSFORMS, "doubled", None)
    del TRANSFORMS["doubled"]
    (toy / "code").mkdir()
    (toy / "code" / "toy2000_doubling.py").write_text(
        "from tvbo.report.figures import register_transform\n\nregister_transform('doubled')(lambda da: 2 * da)\n"
    )
    study = _with_analyses(
        toy,
        """\
          - name: reads_doubled
            callable: {module: numpy, name: mean}
            arguments: {a: {used: {analysis: source, output: present, transform: doubled}}}
        """,
    )
    study.figures[0].code_modules = ["toy2000_doubling"]
    problems, _, _ = checks.binding_problems(study, toy / "derivatives" / "tvbo")
    assert not [problem for problem in problems if "reads_doubled" in problem]


def test_a_figure_module_that_exits_at_import_is_listed(toy):
    """A `code_modules` module that calls `sys.exit(0)` as it is imported is listed, rather than ending the check with the module's status."""
    (toy / "code").mkdir()
    (toy / "code" / "toy2000_exits.py").write_text("import sys\n\nsys.exit(0)\n")
    study = _load(toy)
    study.figures[0].code_modules = ["toy2000_exits"]
    problems, _, _ = checks.binding_problems(study, toy / "derivatives" / "tvbo")
    assert "code module toy2000_exits: cannot be imported as its run imports it (SystemExit: 0)" in problems


RAGGED = """\
tvbo_class: tvbo:SimulationStudy
citekey: Rag2000
title: A sweep whose cells hold its output at different lengths
analyses:
  - name: ramps
    callable: {module: tests.test_study_checks, name: ramp}
    explorations: {grid: {space: {arguments.n: {parameter: arguments.n, explored_values: [2, 4]}}}}
    arguments: {n: {value: 2}}
  - name: per_ramp
    callable: {module: tests.test_study_checks, name: total}
    apply_on_dimension: [n]
    arguments: {a: {used: {analysis: ramps, output: ramp}}}
  - name: skipping
    callable: {module: tests.test_study_checks, name: total}
    skips_padding_along: [n]
    arguments: {a: {used: {analysis: ramps, output: ramp}}}
  - name: across
    callable: {module: tests.test_study_checks, name: total}
    arguments: {a: {used: {analysis: ramps, output: ramp}}}
"""


def ramp(n):
    """The values 0 to *n* - 1 along `k`, an output whose length follows the swept *n*."""
    return {"ramp": xr.DataArray(np.arange(float(n)), dims=["k"])}


def total(a):
    """The sum of the values *a* holds."""
    return {"total": xr.DataArray(float(np.nansum(a)))}


def test_an_argument_is_read_over_the_cells_and_padding_its_run_reads_it_over(tmp_path):
    """`ramps` holds `k` at 2 values in one cell and 4 in the other. An analysis mapped over the cells, and one whose function skips their padding, pass as their runs do; one that reads across the cells is listed, as its run is refused."""
    root = tmp_path / "Rag2000"
    root.mkdir()
    (root / "Rag2000.yaml").write_text(RAGGED)
    results = root / "derivatives" / "tvbo"
    study = _load(root)
    analyses = {analysis.name: analysis for analysis in study.analyses}
    run_analysis(analyses["ramps"], results)
    problems, read, waiting = checks.binding_problems(study, results)
    assert (read, waiting) == (3, 0)
    (problem,) = problems
    assert problem.startswith("analysis across, argument a: cannot be read as its run reads it (ValueError: ")
    assert "different extents" in problem
    for name in ("per_ramp", "skipping"):
        run_analysis(analyses[name], results)
    with pytest.raises(ValueError, match="hold 'k' at different extents"):
        run_analysis(analyses["across"], results)


MACHINES = """\
tvbo_class: tvbo:SimulationStudy
citekey: Mac2000
title: A sweep whose cells along one axis were timed on two machine classes
analyses:
  - name: timed
    callable: {module: tests.test_study_checks, name: timed}
    explorations: {grid: {space: {arguments.x: {parameter: arguments.x, explored_values: [1.0, 2.0]}, arguments.trial: {parameter: arguments.trial, explored_values: [1, 2]}}}}
    arguments: {x: {value: 1.0}, trial: {value: 1}}
  - name: per_cell
    callable: {module: tests.test_study_checks, name: total}
    apply_on_dimension: [x, trial]
    arguments: {a: {used: {analysis: timed, output: wall_time}}}
  - name: per_x
    callable: {module: tests.test_study_checks, name: total}
    apply_on_dimension: [x]
    arguments: {a: {used: {analysis: timed, output: wall_time}}}
  - name: per_x_skipping
    callable: {module: tests.test_study_checks, name: total}
    apply_on_dimension: [x]
    skips_padding_along: [trial]
    arguments: {a: {used: {analysis: timed, output: wall_time}}}
  - name: per_x_equation
    equation: {rhs: 2 * a}
    execution: {backend: tvboptim}
    apply_on_dimension: [x]
    arguments: {a: {used: {analysis: timed, output: wall_time}}}
  - name: mean_over_trials
    equation: {rhs: 2 * a}
    execution: {backend: tvboptim}
    apply_on_dimension: [trial]
    aggregate: {over: trial}
    arguments: {a: {used: {analysis: timed, output: wall_time}}}
"""


def timed(x, trial):
    """A timing record of two evaluations of *x* seconds each, timed on a Xeon in the first *trial* and on an EPYC in any other."""
    return {
        "wall_time": xr.DataArray(np.full(2, x), dims=["evaluation"], attrs={"cpu_model": "Xeon" if trial == 1 else "EPYC"})
    }


def test_each_cell_an_analysis_maps_over_is_cut_as_its_run_cuts_it(tmp_path):
    """`timed` holds its cells along `trial` timed on two machine classes. An analysis mapped over every cell passes, as its run does; one mapped over `x` alone, whose cells each hold both classes along `trial`, is listed whether its function skips the padding along `trial` or not, in process and as an equation, and so is an equation mapped over `trial` that aggregates over it, as each of their runs is refused."""
    root = tmp_path / "Mac2000"
    root.mkdir()
    (root / "Mac2000.yaml").write_text(MACHINES)
    results = root / "derivatives" / "tvbo"
    study = _load(root)
    analyses = {analysis.name: analysis for analysis in study.analyses}
    run_analysis(analyses["timed"], results)
    problems, read, waiting = checks.binding_problems(study, results)
    refused = ["per_x", "per_x_skipping", "per_x_equation", "mean_over_trials"]
    assert (read, waiting) == (5, 0)
    assert [problem.split(" (")[0] for problem in problems] == [
        f"analysis {name}: cannot be prepared as its run prepares it" for name in refused
    ]
    assert all("sets side by side timing records of different machines" in problem for problem in problems)
    run_analysis(analyses["per_cell"], results)
    for name in refused:
        with pytest.raises(ValueError, match="sets side by side timing records of different machines"):
            run_analysis(analyses[name], results)


def _toy_with(toy: Path, analyses: str, datasets: str = ""):
    """``(problems, checked, waiting, study)``: the study of *toy* with the *analyses*, YAML list entries, declared after its own and the *datasets*, YAML list entries, as its ``datasets:``, and what :func:`tvbo.report.checks.study.binding_problems` finds for it."""
    if datasets:
        (toy / "Toy2000.yaml").write_text(RECIPE + f"datasets:\n{textwrap.indent(textwrap.dedent(datasets), '  ')}")
    study = _with_analyses(toy, analyses)
    return *checks.binding_problems(study, toy / "derivatives" / "tvbo"), study


@pytest.mark.parametrize(
    "declared, refusal",
    [
        (
            "skips_padding_along: [nowhere]\narguments: {a: {used: {analysis: source, output: present}}}",
            "analysis 'refused': `skips_padding_along` names 'nowhere', neither an axis or coordinate an argument carries",
        ),
        (
            "arguments: {a: {used: {analysis: source, output: present}, join: {dim: x, to: b}}}",
            "analysis 'refused', argument 'a': `join.to: b` names no other argument of this analysis",
        ),
        (
            "arguments: {a: {used: {analysis: source, output: present, reconcile: by_label}}}",
            "analysis 'refused', argument 'a': `reconcile: by_label` matches nodes by label, and it carries no axis labelled with names",
        ),
    ],
    ids=["skipped-axis-no-argument-carries", "join-to-no-argument", "by-label-without-names"],
)
def test_what_the_run_refuses_once_every_argument_is_read_is_listed_for_the_analysis(toy, declared, refusal):
    """`skips_padding_along` naming an axis no argument carries, a `join` to no other argument and a `reconcile: by_label` on an argument without names are refused by the run once every argument is read, each argument readable alone: the analysis is listed, with the run's error."""
    problems, read, waiting, study = _toy_with(
        toy, "- name: refused\n  callable: {module: numpy, name: mean}\n" + textwrap.indent(declared, "  ") + "\n"
    )
    assert (len(problems), read, waiting) == (3, 3, 1)
    assert problems[2].startswith(f"analysis refused: cannot be prepared as its run prepares it (ValueError: {refusal}")
    with pytest.raises(ValueError, match=re.escape(refusal)):
        run_analysis(study.analyses[-1], toy / "derivatives" / "tvbo")


@pytest.mark.parametrize(
    "declared, error, refusal",
    [
        (
            "callable: {module: tvbo.run.analysis.statistics.grids, name: at_optimum}\narguments: {scores: {used: {analysis: source, output: present}}, value: {value: 1}, direction: {value: max}}",
            ValueError,
            "analysis 'refused': reads no argument named `scores`",
        ),
        (
            "callable: {module: numpy, name: mean}\nequation: {rhs: 2 * a}\narguments: {a: {used: {analysis: source, output: present}}}",
            ValueError,
            "analysis 'refused': declares `equation:` beside `callable`",
        ),
        (
            "callable: {module: numpy, name: mean}\nexecution: {timing: {repeats: 1}}\narguments: {a: {used: {analysis: source, output: present}}}",
            NotImplementedError,
            "analysis 'refused' declares `execution.timing`, and only an analysis that runs a command",
        ),
        (
            "callable: {module: numpy, name: mean}\nexecution: {backend: julia}\narguments: {a: {used: {analysis: source, output: present}}}",
            NotImplementedError,
            "analysis 'refused' declares `execution.backend: julia`, which has no analysis renderer",
        ),
    ],
    ids=["argument-nothing-reads", "two-forms", "timing-on-a-backend-that-does-not-time", "backend-without-a-renderer"],
)
def test_what_the_run_refuses_before_it_dispatches_a_call_is_listed_for_the_analysis(toy, declared, error, refusal):
    """An argument `at_optimum` does not take, `scores` misspelt for `score`, an equation beside the callable, `execution.timing` on the in-process backend, which times nothing, and a backend that renders no analysis are refused by the run before it dispatches a call, its callable imported to read which arguments it takes: the analysis is listed, with the run's error."""
    problems, read, waiting, study = _toy_with(toy, "- name: refused\n" + textwrap.indent(declared, "  ") + "\n")
    assert (len(problems), read, waiting) == (3, 3, 1)
    assert problems[2].startswith(f"analysis refused: cannot be prepared as its run prepares it ({error.__name__}: {refusal}")
    with pytest.raises(error, match=re.escape(refusal)):
        run_analysis(study.analyses[-1], toy / "derivatives" / "tvbo")


def test_timing_records_of_two_machine_classes_are_refused_across_the_arguments(toy):
    """Two arguments read the timing records of a Xeon and of an EPYC, each readable alone: the analysis that sets them side by side is listed, as its run is refused."""
    results = toy / "derivatives" / "tvbo"
    for name, cpu in (("on_xeon", "Xeon"), ("on_epyc", "EPYC")):
        wall_time = xr.DataArray(np.ones(2), dims=["evaluation"], attrs={"cpu_model": cpu})
        xr.Dataset({"observation__wall_time": wall_time}).to_netcdf(container_path(name, results), engine="h5netcdf")
    problems, read, waiting, study = _toy_with(
        toy,
        """\
          - name: on_xeon
            callable: {module: tvbo.run.analysis.statistics.grids, name: at_optimum}
            arguments: {score: {value: 1}, value: {value: 1}, direction: {value: max}}
          - name: on_epyc
            callable: {module: tvbo.run.analysis.statistics.grids, name: at_optimum}
            arguments: {score: {value: 1}, value: {value: 1}, direction: {value: max}}
          - name: compare
            callable: {module: numpy, name: allclose}
            arguments:
              a: {used: {analysis: on_xeon, output: wall_time}}
              b: {used: {analysis: on_epyc, output: wall_time}}
        """,
    )
    assert (len(problems), read, waiting) == (3, 4, 1)
    assert problems[2].startswith(
        "analysis compare: cannot be prepared as its run prepares it (ValueError: analysis 'compare': sets side by side timing records of different machines, argument 'a' from Xeon and argument 'b' from EPYC"
    )
    with pytest.raises(ValueError, match="argument 'a' from Xeon and argument 'b' from EPYC"):
        run_analysis(study.analyses[-1], results)


def test_a_cohort_not_on_this_machine_waits_beside_a_run_entry_that_is_there(toy):
    """A stack reads the container of `source`, which is there, and a cohort whose files are not on this machine: the analysis waits for the cohort and blames no file."""
    problems, read, waiting, _ = _toy_with(
        toy,
        """\
          - name: reads_a_cohort_too
            callable: {module: numpy, name: mean}
            arguments:
              a:
                stack:
                  dims: [k]
                  entries:
                    - {labels: {k: {value: run}}, used: {analysis: source, output: present}}
                    - {labels: {k: {value: cohort}}, used: {cohort: four, query: {atlas: Toy, desc: SC, suffix: relmat}, output: weight}}
        """,
        datasets="""\
          - dataset_id: elsewhere
            bids_root: not_on_this_machine
            cohorts: [{cohort_id: four, members: ["01"]}]
        """,
    )
    assert (len(problems), read, waiting) == (2, 3, 2)
    assert not any("reads_a_cohort_too" in problem for problem in problems)


def test_a_declaration_error_is_worded_as_the_argument_s(toy):
    """An argument that declares both `value` and `used` is listed for that argument, worded as the run refuses it, and blames no file."""
    problems, read, waiting, _ = _toy_with(
        toy,
        """\
          - name: value_and_used
            callable: {module: numpy, name: mean}
            arguments: {a: {value: 1, used: {analysis: source, output: present}}}
        """,
    )
    assert (len(problems), read, waiting) == (3, 3, 1)
    assert problems[2] == (
        "analysis value_and_used, argument a: cannot be read as its run reads it (ValueError: analysis 'value_and_used', argument 'a': `value` and `used` are mutually exclusive — an argument is either a literal or a sourced array.)"
    )


def test_an_argument_whose_container_is_there_is_read_beside_one_that_waits(toy):
    """`a` reads `reads_present`, an analysis not run yet, and `b` an output the container of `source` does not hold: `b` is listed with the run's error, and the analysis waits for `a`."""
    problems, read, waiting, _ = _toy_with(
        toy,
        """\
          - name: one_waits
            callable: {module: numpy, name: allclose}
            arguments:
              a: {used: {analysis: reads_present, output: mean}}
              b: {used: {analysis: source, output: absent}}
        """,
    )
    assert (len(problems), read, waiting) == (3, 3, 2)
    assert problems[2].startswith("analysis one_waits, argument b: cannot be read as its run reads it (KeyError: ")


def test_every_argument_whose_read_fails_is_listed(toy):
    """`a` and `b` read outputs the container of `source` does not hold: each is listed with the run's error, though the run is refused at `a` alone."""
    problems, read, waiting, _ = _toy_with(
        toy,
        """\
          - name: both_fail
            callable: {module: numpy, name: allclose}
            arguments:
              a: {used: {analysis: source, output: absent}}
              b: {used: {analysis: source, output: gone}}
        """,
    )
    assert (len(problems), read, waiting) == (4, 4, 1)
    assert [problem.partition(" (")[0] for problem in problems[2:]] == [
        f"analysis both_fail, argument {argument}: cannot be read as its run reads it" for argument in ("a", "b")
    ]
    assert all("(KeyError: " in problem for problem in problems[2:])


@pytest.mark.parametrize(
    "declared, listed",
    [
        (
            "callable: {module: reads_a_missing_table, name: reduce}\narguments: {x: {value: 1}}",
            "analysis refused: cannot be prepared as its run prepares it (FileNotFoundError: ",
        ),
        (
            "callable: {module: numpy, name: mean}\narguments: {a: {used: {iri: tvbo:networks/NoSuchNet, output: weight}}}",
            "analysis refused, argument a: cannot be read as its run reads it (FileNotFoundError: ",
        ),
    ],
    ids=["module-that-cannot-be-imported", "misspelt-network"],
)
def test_a_missing_file_that_no_reference_locates_is_listed_and_not_waited_for(toy, declared, listed):
    """A study module that opens a file it does not find as it is imported, and an `iri` naming `NoSuchNet`, which is no network, raise `FileNotFoundError` in the run; neither is a container, cohort or network file located and not on disk, so the analysis is listed with the run's error and does not wait."""
    code = toy / "code"
    code.mkdir()
    (code / "reads_a_missing_table.py").write_text(
        "TABLE = open(__file__ + '.csv').read()\n\n\ndef reduce(x):\n    return x\n"
    )
    problems, _, waiting, study = _toy_with(toy, "- name: refused\n" + textwrap.indent(declared, "  ") + "\n")
    assert (len(problems), waiting) == (3, 1)
    assert problems[2].startswith(listed)
    with pytest.raises(FileNotFoundError) as refused:
        run_analysis(study.analyses[-1], toy / "derivatives" / "tvbo")
    assert f"(FileNotFoundError: {refused.value})" in problems[2]


def test_a_study_module_that_exits_as_it_is_imported_is_listed_and_the_report_finishes(scaffold):
    """A module in `code/` that calls `sys.exit(0)` as it is imported, the callable of an analysis, is listed for that analysis, and `tvbo validate study` finishes its report and exits non-zero rather than with the module's status."""
    (scaffold / "code" / "exits_at_import.py").write_text("import sys\n\nsys.exit(0)\n")
    recipe = scaffold / "Demo1999.yaml"
    recipe.write_text(
        recipe.read_text()
        + "analyses:\n  - {name: exits, callable: {module: exits_at_import, name: reduce}, arguments: {x: {value: 1}}}\n"
    )
    result = CliRunner().invoke(app, ["validate", "study", str(scaffold)])
    assert result.exit_code != 0
    assert "  analysis exits: cannot be prepared as its run prepares it (SystemExit: 0)\n" in result.output
    assert "1 problem(s) in" in result.output


def test_each_path_a_command_takes_is_listed_for_its_own_argument(toy):
    """A command takes `program`, a file not on disk, and `log`, a file reference that declares a `sel`, as paths, and reads `w` from an output the container of `source` does not hold: each is listed for its argument with the run's error, though the run is refused at `program` alone."""
    problems, read, waiting, study = _toy_with(
        toy,
        """\
          - name: paths
            execution: {backend: command}
            callable: {name: toy, command: {argv: ["{program}", "{log}", "{w}"], outputs: {total: {file: total.txt}}}}
            arguments:
              program: {used: {iri: sourcedata/missing.py}}
              log: {used: {iri: log.txt, sel: {x: 1}}}
              w: {used: {analysis: source, output: absent}}
        """,
    )
    assert (len(problems), read, waiting) == (5, 3, 1)
    assert [problem.partition(" (")[0] for problem in problems[2:]] == [
        f"analysis paths, argument {argument}: cannot be read as its run reads it" for argument in ("program", "log", "w")
    ]
    assert [problem.partition(" (")[2].partition(":")[0] for problem in problems[2:]] == [
        "FileNotFoundError",
        "ValueError",
        "KeyError",
    ]
    with pytest.raises(FileNotFoundError, match="argument 'program'"):
        run_analysis(study.analyses[-1], toy / "derivatives" / "tvbo", source_dir=toy)


IRI_STUDY = """\
tvbo_class: tvbo:SimulationStudy
citekey: Iri2000
experiments:
  - iri: tvbo:experiments/RWW_BOLD_FC_Optimization
  - id: 1
    dynamics: {iri: tvbo:models/ReducedWongWangExcInh}
    network: {number_of_nodes: 2, edges: [{source: 0, target: 1, weight: 1.0}]}
    integration: {method: Euler, duration: 10.0, step_size: 1.0}
    observations:
      bold:
        iri: tvbo:observation_models/bold_gamma
        source: [S_e]
"""


def test_native_exempts_what_a_tvbo_iri_brings_and_judges_what_the_study_adds(tmp_path):
    """A curated record reached through a tvbo ``iri`` (an experiment with inline ``source_code``, an observation model with a library class) is tvbo's implementation, its library bindings included; a callable the study's own text adds inside that block is the study's."""
    root = tmp_path / "Iri2000"
    root.mkdir()
    (root / "Iri2000.yaml").write_text(IRI_STUDY)
    assert checks.non_native(_load(root), root) == []
    added = "        pipeline:\n          - {name: extra, callable: {module: numpy, name: mean}}\n"
    (root / "Iri2000.yaml").write_text(IRI_STUDY + added)
    assert checks.non_native(_load(root), root) == [
        "library callable numpy.mean: 1 use(s), first at study.experiments[1].observations[bold].pipeline[extra].callable"
    ]


def test_native_reads_a_callable_the_study_states_through_a_merge_key(tmp_path):
    """A module brought in by ``<<: *anchor`` is the study's text as much as one written out."""
    root = tmp_path / "Merge2000"
    root.mkdir()
    (root / "Merge2000.yaml").write_text(
        IRI_STUDY.replace(
            "citekey: Iri2000", "citekey: Merge2000\nanalyses:\n  - {name: peak, callable: &np {module: numpy, name: max}}"
        )
        + "        pipeline:\n          - {name: extra, callable: {<<: *np, name: mean}}\n"
    )
    assert checks.non_native(_load(root), root) == [
        "library callable numpy.max: 1 use(s), first at study.analyses[peak].callable",
        "library callable numpy.mean: 1 use(s), first at study.experiments[1].observations[bold].pipeline[extra].callable",
    ]


CLAIM = """
targets:
  - id: T1
    claim: {statement: The rate rises, quote: The rate rises., locus: Abstract}
    divergences: [D1]
    quantities: [{name: rise, reproduced: {used: {analysis: source, output: present}}}]
    tests: [{label: rise, value: rise, criteria: [{op: gt, bound: 0, basis: the claim}], rationale: a rise is positive}]
divergences:
  - {id: D1, label: Another seed, between: paper_unclear, where: numerics, evidence: No seed is printed., effect: number, outcome: answered}
provenance: {derived_from: the paper}
"""


UNPAIRED = RECIPE.replace("name: replication_pairs", "name: paired_by_hand")
"""The recipe with its pairs analysis under another name, since the targets write a container of that one."""


def _faulty(old: str, new: str) -> str:
    assert CLAIM.count(old) == 1
    return CLAIM.replace(old, new)


@pytest.mark.parametrize(
    ("block", "problem"),
    [
        (CLAIM, None),
        ("", None),
        (_faulty(", quote: The rate rises.", ""), "target T1: its claim has no quote"),
        (_faulty(", locus: Abstract", ""), "target T1: its claim has no locus"),
        (_faulty(", rationale: a rise is positive", ""), "target T1, test 1: no rationale says why it decides the claim"),
        (_faulty(", basis: the claim", ""), "target T1, test 1: the criterion 0 has no basis"),
        (
            _faulty("divergences: [D1]", "divergences: [D2]"),
            "target T1: no divergence is declared as 'D2'",
        ),
        (_faulty("evidence: No seed is printed., ", ""), "divergence D1: no evidence"),
        (
            _faulty("provenance: {derived_from: the paper}", ""),
            "the study's provenance does not say what the specification is derived from",
        ),
    ],
    ids=["complete", "no targets", "quote", "locus", "rationale", "basis", "undeclared", "evidence", "provenance"],
)
def test_a_replications_argument_is_complete(toy, block, problem):
    (toy / "Toy2000.yaml").write_text(UNPAIRED + block)
    assert checks.claim_problems(_load(toy)) == ([problem] if problem else [])


def test_a_paper_missing_from_the_bibliography_is_named(toy):
    """The claims are cited by the study's label, so its paper stands under that key in `docs/references.bib`."""
    (toy / "Toy2000.yaml").write_text(UNPAIRED + CLAIM)
    study = _load(toy)
    key = study.study_label()
    (problem,) = checks.citation_problems(study, toy)
    assert problem.startswith(f"docs/references.bib: no entry {key!r}")
    (toy / "docs").mkdir()
    (toy / "docs" / "references.bib").write_text(f"@article{{{key},\n  title = {{Toy}}\n}}\n")
    assert checks.citation_problems(study, toy) == []


def test_an_input_that_is_not_on_disk_is_not_judged(toy):
    """A checkout holds no source data, so an experiment that reads a network from them cannot be built there."""
    record = yaml.safe_load(UNPAIRED + CLAIM)
    record["experiments"][0]["network"] = {"bids_dir": "sourcedata/none"}
    (toy / "Toy2000.yaml").write_text(yaml.safe_dump(record))
    study = _load(toy)
    with pytest.raises(ValueError, match="No BEP017 relmat files"):
        study.get_experiment(study.experiment_ids()[0])
    assert checks.claim_problems(study) == []


def test_a_text_the_report_has_no_place_for_is_named(toy):
    (toy / "Toy2000.yaml").write_text(UNPAIRED + CLAIM + "report_texts: [{name: epilogue, text: The end.}]\n")
    (problem,) = checks.claim_problems(_load(toy))
    assert problem.startswith("report_texts: the report has no text 'epilogue'; it has ")
