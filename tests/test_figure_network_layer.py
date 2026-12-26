"""A figure layer bound to a network reference reads that network's layers, as an analysis does.

``used: {iri: <network>, output: weight}`` names a network, by a curated id or by the path of a network sidecar in the study (the recipe's own network fragment), and reads the layer as the network delivers it: its sources read, its transforms applied, its nodes labelled. A figure drawing a connectome therefore needs no run to have frozen it first, and a selection picks a node by its label.

Self-contained: a synthetic network sidecar in ``tmp_path`` beside a curated one, rendered under Agg.
"""

from __future__ import annotations

import numpy as np
import pytest

import tvbo.specify.datamodel.pydantic as P
from tvbo.report.figures import bsplot
from tvbo.specify.sources.cohort import network_array
from tvbo.specify.sources.dataref import network_file
from tvbo.specify.sources.network_io import load_declared_network

CURATED = "tvbo:networks/SmileyNetwork"
LABELS = ["A", "B", "C"]
WEIGHTS = np.array([[0.0, 1.0, 2.0], [0.5, 0.0, 3.0], [4.0, 0.25, 0.0]])


@pytest.fixture
def study(tmp_path):
    """A study root holding a network sidecar under ``spec/``, as a recipe's network fragment sits."""
    from tvbo import Network
    from tvbo.specify.sources.study_layout import study_path

    study_path("results", root=tmp_path).mkdir(parents=True)
    (tmp_path / "spec").mkdir()
    Network.from_matrix(weights=WEIGHTS, labels=LABELS).save(str(tmp_path / "spec" / "atlas-toy_network.yaml"))
    return tmp_path


def _figure(used, kind="heatmap", mark=None, encoding=None):
    """One panel whose one layer reads *used*, a matrix with its rows down the y axis unless *encoding* says otherwise."""
    layer = P.Layer(used=P.DataRef(**used), mark=mark, encoding=encoding or {"x": "node_j", "y": "node_i"})
    return P.Figure(name="net", layout="a", panels={"a": P.Panel(panel_key="a", kind=kind, layers=[layer])})


def _mesh(fig):
    """The array the heatmap painted."""
    mesh = next(c for c in fig.axes[0].collections if type(c).__name__ == "QuadMesh")
    return np.asarray(mesh.get_array()).reshape(mesh.get_coordinates().shape[0] - 1, -1)


def test_a_curated_network_gives_its_layer(study):
    """A curated network named by its IRI paints the layer that network delivers."""
    path = network_file(CURATED)
    expected = network_array(load_declared_network(path), "weight", path.name)
    fig = bsplot.render(_figure({"iri": CURATED, "output": "weight"}), str(study), str(study / "out.png"))
    np.testing.assert_allclose(_mesh(fig), np.asarray(expected.values))


def test_the_recipes_network_fragment_gives_its_layer(study):
    """A network sidecar beside the study is named by its path relative to the study root."""
    fig = bsplot.render(_figure({"iri": "spec/atlas-toy_network.yaml", "output": "weight"}), str(study), str(study / "o.png"))
    np.testing.assert_allclose(_mesh(fig), WEIGHTS)


def test_a_node_is_selected_by_its_label(study):
    """A selection on the node axis takes the row of the node it names, whatever position the network stores it at."""
    used = {"iri": "spec/atlas-toy_network.yaml", "output": "weight", "sel": {"node_i": P.Argument(name="node_i", value="C")}}
    fig = bsplot.render(
        _figure(used, kind="cartesian", mark="bar", encoding={"x": "node_j"}), str(study), str(study / "o.png")
    )
    heights = [p.get_height() for p in fig.axes[0].patches]
    np.testing.assert_allclose(heights, WEIGHTS[2])
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == LABELS


def test_a_network_reference_is_no_container_for_the_render_rule(study):
    """A network is source, not a product of the study, so a figure's render rule does not wait on a container for it."""
    from tvbo.report.figures import workflow as figure_workflow

    fig = _figure({"iri": CURATED, "output": "weight"})
    assert figure_workflow._figure_inputs(fig, study, {}, {}) == []
    assert not figure_workflow._has_unresolved_used(fig, study, {}, {})
