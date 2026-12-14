"""The content checks of ``tvbo validate study`` (:mod:`tvbo.utils.study_checks`): one failing study per check, and the clean case beside it."""

from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml
from typer.testing import CliRunner

from tvbo.analysis.replication import pairs_payload
from tvbo.cli import app
from tvbo.data import analysis_io
from tvbo.data.analysis_io import container_path
from tvbo.data.dataref import sidecar_path
from tvbo.utils import study_checks as checks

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
    callable: {module: tvbo.analysis.statistics, name: at_optimum}
    arguments: {x: {value: 1}}
  - name: reads_present
    callable: {module: numpy, name: mean}
    arguments: {x: {used: {analysis: source, output: present}}}
  - name: reads_absent
    callable: {module: tvboptim.observations.observation, name: compute_fc}
    arguments: {x: {used: {analysis: source, output: absent}}}
  - name: reads_undeclared
    callable: {module: toy_module, name: reduce}
    arguments: {x: {used: {experiment: 99, output: V}}}
  - name: reads_unrun
    callable: {module: tvbo.analysis.statistics, name: at_optimum}
    arguments: {x: {used: {experiment: 1, output: V}}}
  - name: replication_pairs
    callable: {module: tvbo.analysis.statistics, name: at_optimum}
    arguments: {x: {value: 1}}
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


def test_a_binding_inside_a_stacked_argument_is_checked(toy, monkeypatch):
    """Every DataRef an argument reads is checked, the entries of a ``stack`` with its ``used``, through :func:`tvbo.data.analysis_io.argument_refs`."""
    from tvbo.datamodel.pydantic import DataRef

    extra = DataRef(analysis="source", output="stacked_absent")
    monkeypatch.setattr(analysis_io, "argument_refs", lambda arg: [getattr(arg, "used", None), extra], raising=False)
    problems, read, waiting = checks.binding_problems(_load(toy), toy / "derivatives" / "tvbo")
    assert sum("'stacked_absent'" in p for p in problems) == 6


def test_a_label_reference_is_checked_as_the_reference_it_labels(toy, monkeypatch):
    """A `sel` label read from a reference must name what the study declares, and waits for a container not on disk, as the reference it labels does; a label that cannot be read is one listed problem, not a crash."""
    from tvbo.datamodel.pydantic import DataRef

    results = toy / "derivatives" / "tvbo"
    container_path("replication_pairs", results).write_bytes(b"no container")

    def labelled(analysis):
        return DataRef(analysis="source", output="present", sel={"x": {"used": {"analysis": analysis, "output": "pick"}}})

    refs = [labelled("nowhere"), labelled("reads_unrun"), labelled("replication_pairs")]
    monkeypatch.setattr(analysis_io, "argument_refs", lambda arg: refs, raising=False)
    problems, read, waiting = checks.binding_problems(_load(toy), results)
    undeclared = [p for p in problems if "reads analysis 'nowhere', which the study does not declare" in p]
    unreadable = [p for p in problems if "does not give 'present'" in p]
    assert (len(undeclared), len(unreadable), len(problems), waiting, read) == (6, 6, 12, 6, 6)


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
