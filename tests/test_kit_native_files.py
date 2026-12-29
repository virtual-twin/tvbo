"""A workflow kit carries tvbo-native files only.

A foreign file, a workbook or a delimited table, is read in one place, the declared ``table:`` conversion into a container, and a kit runs that conversion when it is built: the container travels under the name an analysis writes, no rule converts it, and the file stays behind. An analysis whose arguments name such a file is left out of the kit with what reads it, and a network a parameter reads through ``used:`` is frozen beside the experiment's spec.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from tests.test_study_kit_analyses import _emit, _rule, _run_on_node
from tvbo import Network, SimulationStudy
from tvbo.generate.formats import is_foreign
from tvbo.run.analysis.digests import foreign_files
from tvbo.run.study.errors import StudyRunError
from tvbo.run.workflow.kit.frozen import _freeze_referenced_networks
from tvbo.specify.datamodel import Analysis, DataRef
from tvbo.specify.sources import dataref

pytestmark = pytest.mark.backend_jax

WEIGHTS = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])
"""The connectome whose node strengths the experiment's parameter `s` reads."""

LOSS = (10.0, 20.0, 30.0, 40.0)
"""The loss of the workbook's landscape at (G, w) = (1, 0.1), (1, 0.2), (2, 0.1), (2, 0.2)."""

EXPERIMENT = """tvbo_class: tvbo:SimulationStudy
key: KitNative
title: A kit of native files
experiments:
  - id: 1
    dynamics:
      name: Decay
      state_variables:
        x: {equation: {rhs: "-k * s * x"}}
      parameters:
        k: {value: 2.0}
        s: {used: {iri: spec/strengths_network.yaml, output: instrength}, shape: "(n_nodes,)"}
    network: {data_file: spec/strengths_network.yaml}
    integration: {duration: 10.0, step_size: 0.1}
"""
"""The study's one experiment, whose parameter `s` reads the node strengths of a network file through `used:`."""

STUDY = (
    EXPERIMENT
    + """analyses:
  - name: grid
    table:
      source: sourcedata/SourceData.xlsx
      variables:
        - {name: loss, sheet: landscape, column: loss, dims: [G, w]}
  - name: best
    callable: {module: native_stats, name: twice}
    arguments:
      m: {used: {analysis: grid, output: loss}}
  - name: direct
    callable: {module: native_stats, name: cells}
    arguments:
      workbook: {value: sourcedata/SourceData.xlsx}
  - name: after_direct
    callable: {module: native_stats, name: twice}
    arguments:
      m: {used: {analysis: direct, output: n}}
"""
)
"""The experiment beside a workbook conversion `grid` read by `best`, and `direct`, which opens the workbook in its own call, read by `after_direct`."""

CODE = '''"""The callables of the synthetic study."""

import numpy as np
import pandas as pd


def twice(m):
    return {"t": np.asarray(m) * 2}


def cells(workbook):
    return {"n": np.asarray([pd.read_excel(workbook, sheet_name="landscape").size])}
'''


def _write_workbook(path: Path, loss=LOSS) -> None:
    """The workbook at *path*: a sheet `landscape` listing *loss* one row per cell of the (G, w) grid. Skipped without openpyxl, which writes it and which its conversion reads it with."""
    pytest.importorskip("openpyxl")
    frame = pd.DataFrame({"G": [1.0, 1.0, 2.0, 2.0], "w": [0.1, 0.2, 0.1, 0.2], "loss": list(loss)})
    with pd.ExcelWriter(path) as writer:
        frame.to_excel(writer, sheet_name="landscape", index=False)


def _write_study(root: Path, study: str = STUDY) -> Path:
    """*study* saved at *root* beside its network and its code; the recipe's path. The workbook its analyses read is written apart (:func:`_write_workbook`), so a test of the experiment alone needs no reader of it."""
    for folder in ("code", "sourcedata", "spec"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    Network.from_matrix(weights=WEIGHTS, labels=["A", "B", "C"]).save(root / "spec" / "strengths_network.yaml")
    (root / "code" / "native_stats.py").write_text(CODE, encoding="utf-8")
    (root / "KitNative.yaml").write_text(study, encoding="utf-8")
    return root / "KitNative.yaml"


@pytest.fixture(scope="module")
def emitted(tmp_path_factory) -> SimpleNamespace:
    """The synthetic study at ``root`` and its Snakemake kit ``kit``, emitted once, with what the emission printed."""
    root = tmp_path_factory.mktemp("native")
    recipe = _write_study(root)
    _write_workbook(root / "sourcedata" / "SourceData.xlsx")
    made = _emit(recipe, root / "kit")
    assert made.exit_code == 0, made.output
    return SimpleNamespace(root=root, kit=root / "kit", output=made.output)


def _loss(container: Path) -> np.ndarray:
    """The `loss` a conversion's *container* holds, on its (G, w) grid."""
    with xr.open_dataset(container, engine="h5netcdf") as ds:
        return ds["observation__loss"].transpose("G", "w").values


def test_foreign_is_what_the_table_importer_reads():
    """A foreign file is one only the `table` conversion reads, by the suffixes its importer claims, and a tvbo container or spec is none."""
    assert all(is_foreign(f"sourcedata/x{suffix}") for suffix in (".xlsx", ".csv", ".tsv", ".XLSX", ".npz"))
    assert not any(is_foreign(f"x{suffix}") for suffix in (".h5", ".yaml", ".npy", ""))


def test_a_conversion_is_no_rule_and_travels_as_its_container(emitted):
    """The workbook is converted when the kit is built; its container and sidecar are staged under the name the analysis writes, and the rule reading it takes that container as an input."""
    snakefile = (emitted.kit / "Snakefile").read_text()
    assert "rule KitNative_ana_grid:" not in snakefile
    assert "ana-grid" not in _rule(snakefile, "all")
    assert 'f"{OUT_DIR}/ana-grid_result.h5",' in _rule(snakefile, "KitNative_ana_best")
    staged = emitted.kit / "derivatives" / "tvbo" / "ana-grid_result.h5"
    assert staged.with_suffix(".yaml").is_file()
    np.testing.assert_array_equal(_loss(staged), np.reshape(LOSS, (2, 2)))


def test_the_kit_holds_no_foreign_file(emitted):
    """Neither the workbook a conversion reads nor the one an analysis opens itself travels, and the kit lists neither as a file to stage."""
    assert [p.relative_to(emitted.kit) for p in emitted.kit.rglob("*") if p.is_file() and is_foreign(p)] == []


def test_a_rule_reading_the_conversion_runs_where_the_workbook_is_not(emitted, tmp_path, monkeypatch):
    """On a host that holds only the kit, the rule reading the conversion reads its staged container and opens no workbook."""
    results = _run_on_node(emitted.kit, tmp_path / "node", monkeypatch, "best")
    with xr.open_dataset(results / "ana-best_result.h5", engine="h5netcdf") as best:
        np.testing.assert_array_equal(best["observation__t"].values, 2 * np.reshape(LOSS, (2, 2)))


def test_a_changed_workbook_is_converted_again_and_an_unchanged_one_is_kept(tmp_path):
    """The staged sidecar records the workbook's digest, so emitting again over the same workbook leaves the container as it was and no rule reruns, and a changed workbook is converted again."""
    recipe = _write_study(tmp_path)
    _write_workbook(tmp_path / "sourcedata" / "SourceData.xlsx")
    staged = tmp_path / "kit" / "derivatives" / "tvbo" / "ana-grid_result.h5"
    assert _emit(recipe, tmp_path / "kit").exit_code == 0
    first = staged.stat().st_mtime_ns
    again = _emit(recipe, tmp_path / "kit")
    assert again.exit_code == 0, again.output
    assert staged.stat().st_mtime_ns == first
    _write_workbook(tmp_path / "sourcedata" / "SourceData.xlsx", loss=(1.0, 2.0, 3.0, 4.0))
    changed = _emit(recipe, tmp_path / "kit")
    assert changed.exit_code == 0, changed.output
    np.testing.assert_array_equal(_loss(staged), [[1.0, 2.0], [3.0, 4.0]])


def test_a_conversion_whose_file_is_not_on_this_machine_stops_the_kit(tmp_path):
    made = _emit(_write_study(tmp_path), tmp_path / "kit")
    assert made.exit_code != 0
    assert "'grid'" in made.output and "not on this machine" in made.output


def test_a_kit_fetches_a_table_only_to_convert_it(tmp_path):
    """The container of a workbook that is converted already serves another emission without the workbook; one that has to be converted and cannot be fetched stops the kit, by the analysis's name."""
    workbook = tmp_path / "sourcedata" / "SourceData.xlsx"
    source = "source: sourcedata/SourceData.xlsx"
    assert STUDY.count(source) == 1
    recipe = _write_study(tmp_path)
    _write_workbook(workbook)
    digest = hashlib.sha256(workbook.read_bytes()).hexdigest()
    published = f"{source}\n      url: http://127.0.0.1:1/SourceData.xlsx\n      digest: {{SHA-256: {digest}}}"
    recipe.write_text(STUDY.replace(source, published), encoding="utf-8")
    assert _emit(recipe, tmp_path / "kit").exit_code == 0
    workbook.unlink()
    again = _emit(recipe, tmp_path / "kit")
    assert again.exit_code == 0, again.output
    made = _emit(recipe, tmp_path / "other")
    assert made.exit_code != 0
    assert "'grid'" in made.output and "fetching it from http://127.0.0.1:1/SourceData.xlsx failed" in " ".join(
        made.output.split()
    )


def test_a_table_labelled_by_another_table_is_converted_after_it(tmp_path):
    """`grid` takes the labels of its G axis from the table `gains`, which nothing else of the kit reads. The kit carries both, reads the labels from its own conversion and not from this machine's results, and converts `grid` again when only `gains` changed."""
    labels = "index: {G: {labels: {analysis: gains, output: gain}}, w: {positional: true}}"
    grid = "{name: loss, sheet: landscape, column: loss, dims: [G, w]}"
    gains = "  - name: gains\n    table:\n      source: sourcedata/gains.csv\n      variables:\n        - {name: gain, column: gain, dims: [G]}\n"
    assert STUDY.count(grid) == 1
    study = STUDY.replace(grid, f"{{name: loss, sheet: matrix, dims: [G, w], {labels}}}") + gains
    recipe = _write_study(tmp_path, study)
    pytest.importorskip("openpyxl")
    source = tmp_path / "sourcedata"
    pd.DataFrame(np.reshape(LOSS, (2, 2)), columns=["a", "b"]).to_excel(
        source / "SourceData.xlsx", sheet_name="matrix", index=False
    )
    for names in (["high", "low"], ["strong", "weak"]):
        (source / "gains.csv").write_text("G,gain\n" + "".join(f"{n},1.0\n" for n in names), encoding="utf-8")
        made = _emit(recipe, tmp_path / "kit")
        assert made.exit_code == 0, made.output
        with xr.open_dataset(tmp_path / "kit" / "derivatives" / "tvbo" / "ana-grid_result.h5", engine="h5netcdf") as grid_:
            assert grid_["G"].values.tolist() == names

    grid_container = tmp_path / "kit" / "derivatives" / "tvbo" / "ana-grid_result.h5"
    made_at = grid_container.stat().st_mtime_ns
    assert _emit(recipe, tmp_path / "kit").exit_code == 0
    assert grid_container.stat().st_mtime_ns == made_at, "an emission over unchanged tables converts none"
    (source / "gains.csv").write_text("G,gain\nonly,1.0\n", encoding="utf-8")
    assert _emit(recipe, tmp_path / "kit").exit_code != 0
    assert _emit(recipe, tmp_path / "kit").exit_code != 0, (
        "the labels that did not fit are not forgotten once `gains` is converted"
    )


def test_an_analysis_opening_the_workbook_itself_is_left_out_with_what_reads_it(emitted):
    """`direct` hands the workbook's path to its own call, so a node would need the workbook's reader; it and `after_direct`, which reads it, have no rule, and the warning names both and the conversion to read instead."""
    snakefile = (emitted.kit / "Snakefile").read_text()
    assert "KitNative_ana_direct" not in snakefile and "KitNative_ana_after_direct" not in snakefile
    warning = " ".join(emitted.output.split())
    assert "'direct'" in warning and "sourcedata/SourceData.xlsx" in warning and "after_direct" in warning
    assert "used: {analysis: <conversion>, output: <variable>}" in warning


def test_a_network_a_parameter_reads_is_frozen_beside_the_spec(tmp_path):
    """The frozen reference names the copy beside the frozen spec, which hands the parameter the node strengths the study's network does, on a host that holds only the kit."""
    made = _emit(_write_study(tmp_path, EXPERIMENT), tmp_path / "kit")
    assert made.exit_code == 0, made.output
    node = tmp_path / "node"
    shutil.copytree(tmp_path / "kit", node)
    frozen = node / "spec" / "1"
    used = yaml.safe_load((frozen / "experiment.yaml").read_text())["dynamics"]["parameters"]["s"]["used"]
    assert used["iri"] == "strengths_network.yaml"
    assert (frozen / "strengths_network.h5").is_file()
    authored = dataref.resolve_dataref(DataRef(iri="spec/strengths_network.yaml", output="instrength"), source_dir=tmp_path)
    carried = dataref.resolve_dataref(DataRef(**used), source_dir=frozen)
    np.testing.assert_array_equal(carried.values, authored.values)


def test_a_single_experiment_kit_freezes_the_network_a_parameter_reads(tmp_path):
    """A Slurm kit carries the network as a Snakemake kit does, rather than refusing the experiment."""
    made = _emit(_write_study(tmp_path, EXPERIMENT), tmp_path / "kit", engine="slurm")
    assert made.exit_code == 0, made.output
    frozen = yaml.safe_load((tmp_path / "kit" / "spec" / "1.yaml").read_text())
    assert frozen["dynamics"]["parameters"]["s"]["used"]["iri"] == "strengths_network.yaml"
    assert (tmp_path / "kit" / "spec" / "strengths_network.h5").is_file()


@pytest.mark.parametrize(
    ("declared", "replaced", "other"),
    [
        ("k: {value: 2.0}", "k: {used: {iri: other/strengths_network.yaml, output: instrength}}", "strengths_network.yaml"),
        ("iri: spec/strengths_network.yaml", "iri: other/network.yaml", "network.yaml"),
    ],
    ids=["two-networks-of-one-name", "the-connectomes-name"],
)
def test_a_network_frozen_under_a_name_already_taken_is_refused(tmp_path, declared, replaced, other):
    """A network a parameter reads is frozen beside the spec under its own name, so one of the name of another network it reads, or of the experiment's own connectome (`network.yaml`), would be overwritten and one copy would stand for both."""
    recipe = _write_study(tmp_path, EXPERIMENT.replace(declared, replaced))
    (tmp_path / "other").mkdir()
    Network.from_matrix(weights=2 * WEIGHTS, labels=["A", "B", "C"]).save(tmp_path / "other" / other)
    experiment = SimulationStudy.from_file(str(recipe)).get_experiment(1)
    with pytest.raises(StudyRunError):
        _freeze_referenced_networks(experiment, tmp_path / "frozen", [])


def test_a_single_experiment_kit_stops_when_the_network_a_parameter_reads_does_not_freeze(tmp_path, monkeypatch):
    """A Slurm kit whose spec does not freeze runs the authoring spec, whose reference names the network where only this machine holds it, so a freeze that fails for an experiment whose parameter reads a network stops the kit."""

    def fail(*_args):
        raise RuntimeError("the network did not freeze")

    monkeypatch.setattr("tvbo.run.workflow.kit.frozen._freeze_referenced_networks", fail)
    made = _emit(_write_study(tmp_path, EXPERIMENT), tmp_path / "kit", engine="slurm")
    assert made.exit_code != 0
    assert "the network did not freeze" in made.output


STACK = {"dims": ["reading"], "entries": [{"labels": {"reading": {"value": "published"}}, "used": {"iri": "b.csv"}}]}
"""A stack whose one entry reads `b.csv`."""


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"workbook": {"value": "sourcedata/absent.xlsx"}}, ["sourcedata/absent.xlsx"]),
        ({"sheets": {"value": ["a.xlsx", "c.npy"]}, "stacked": {"stack": STACK}}, ["a.xlsx", "b.csv"]),
    ],
    ids=["a-value", "a-list-item-and-a-stack-entry"],
)
def test_a_foreign_file_counts_wherever_an_argument_names_it_and_whether_or_not_this_machine_holds_it(arguments, expected):
    """A file of a foreign format counts as a value, an item of a list value and the reference a stack entry reads, which the call is handed stacked; none of these files is on this machine, and the node would open each all the same."""
    analysis = Analysis(name="direct", callable={"module": "native_stats", "name": "cells"}, arguments=arguments)
    assert foreign_files(analysis) == expected
