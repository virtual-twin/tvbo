"""A kit runs an experiment whose network reads its weights from an analysis (``used: {analysis: …, output: …}``).

The kit is frozen before the analysis has run, so its companion holds no weights, and the sidecar still declares the layer. The companion then claims no such layer, and the job reads the analysis's container; the companion a finished run writes holds the layer and claims it.
"""

import numpy as np
import pytest
from typer.testing import CliRunner

pytest.importorskip("tvboptim")

from tvbo.classes.network import Network  # noqa: E402
from tvbo.cli import app  # noqa: E402

pytestmark = pytest.mark.backend_tvboptim

_STUDY = """
key: Mini
title: "Weights from an analysis"
year: 2026
analyses:
  - name: wiring
    execution: {backend: tvboptim, precision: float64}
    arguments: {table: {value: [[0, 1, 2, 3], [4, 0, 5, 6], [7, 8, 0, 9], [10, 11, 12, 0]]}}
    equation: {rhs: "table / 10"}
    dims: [source, target]
experiments:
  - id: 1
    label: "Four nodes"
    dynamics: {iri: tvbo:models/Generic2dOscillator}
    network:
      number_of_nodes: 4
      edges: [{label: weight, used: {analysis: wiring, output: wiring}}]
      coupling: {c: {iri: tvbo:coupling_functions/Linear}}
    integration: {method: Heun, step_size: 0.1, duration: 1.0}
"""


def _invoke(*args):
    result = CliRunner().invoke(app, [str(a) for a in args])
    assert result.exit_code == 0, result.output + repr(result.exception)


def test_a_kit_integrates_the_weights_its_analysis_computes(tmp_path):
    recipe, kit = tmp_path / "Mini.yaml", tmp_path / "kit"
    recipe.write_text(_STUDY)
    _invoke("workflow", "snakemake", recipe, "--experiment", 1, "--backend", "tvboptim", "-o", kit)
    frozen = Network.from_file(str(kit / "spec" / "1" / "network.yaml"))
    assert frozen.matrix_names == [] and frozen.stored_format("weight") is None

    results = kit / "derivatives"
    _invoke("run", kit / "spec" / "study.yaml", "--analysis", "wiring", "--results-root", results, "-o", results)
    _invoke("run", kit / "spec" / "1" / "experiment.yaml", "--results-root", results, "-o", results / "1")
    finished = Network.from_file(str(next((results / "1").glob("*_network.yaml"))))
    assert finished.matrix_names == finished.hold_stored_layers() == ["weight"]
    np.testing.assert_allclose(finished.matrix("weight", format="dense")[3], [1.0, 1.1, 1.2, 0.0])
