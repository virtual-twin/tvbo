"""The Python :func:`tvbo.codegen.python_source.python_source` writes from a YAML document builds the record the loader builds from it."""

import ast
from pathlib import Path

import pytest

from tvbo import datamodel as dm
from tvbo.codegen.python_source import python_source

FIGURE_SPECS = sorted((Path(__file__).parents[1] / "docs" / "2-specify" / "Figures" / "study").rglob("*_figure.yaml"))

FIGURE = """
name: activity
layout: "ab"
panels:
  a:
    kind: cartesian
    legend: upper right
    xlim: [0, 1]
    layers:
      - used: {experiment: 1, output: eeg, sel: {node: [0, 3]}}
        mark: line
        encoding: {x: time, color: node, display: {x: {factor: 0.001}}}
        style: {color: "#1f77b4", opts: {linewidth: 1.3}}
  b:
    kind: surface
    layers: [{used: {experiment: 1, output: eeg}}]
    surface: {atlas: tvbo:atlases/tpl-MNI152NLin2009cAsym_atlas-DesikanKilliany_dseg, view: dorsal}
"""

EXPERIMENT = """
label: "A single Jansen-Rit column"
dynamics:
  iri: tvbo:models/JansenRit
network:
  number_of_regions: 1
integration: {method: Heun, dt: 0.5, duration: 100.0}
"""


def _built(source, cls):
    """The record the generated Python for *source* builds, and the one the public loader builds."""
    namespace: dict = {}
    exec(python_source(source, cls), namespace)
    loaded = cls.from_file(source) if isinstance(source, Path) else cls.from_string(source)
    (built,) = (value for value in namespace.values() if isinstance(value, cls))
    return built, loaded


def test_a_figure_builds_the_record_its_yaml_loads():
    """Keyed panels, a selection, a display factor, a terse legend and style options all arrive as the loader reads them."""
    built, loaded = _built(FIGURE, dm.Figure)
    assert built == loaded


def test_a_keyed_collection_is_the_list_of_its_members_each_stating_its_key():
    """A panel is written once with its key, not as a mapping key and again inside the member."""
    code = python_source(FIGURE, dm.Figure)
    assert 'Panel(\n            panel_key="a",' in code
    assert '"a": Panel' not in code
    assert 'sel={"node": [0, 3]}' in code


def test_another_class_folds_its_aliases_to_canonical_slots():
    """The generator is not figure-specific: an experiment's ``dt`` and ``number_of_regions`` come out as ``step_size`` and ``number_of_nodes``."""
    built, loaded = _built(EXPERIMENT, dm.SimulationExperiment)
    assert built.model_dump(exclude={"id"}) == loaded.model_dump(exclude={"id"})  # each experiment built takes the next id
    code = python_source(EXPERIMENT, dm.SimulationExperiment)
    assert "step_size=0.5" in code and "number_of_nodes=1" in code
    assert "dt=" not in code


def test_every_class_the_expression_calls_is_imported():
    """The emitted code runs on its own: its first statement imports every class it calls."""
    imports = ast.parse(python_source(FIGURE, dm.Figure)).body[0]
    assert imports.module == "tvbo.datamodel"
    assert [alias.name for alias in imports.names] == [
        "DataRef",
        "DisplayScale",
        "Encoding",
        "Figure",
        "Layer",
        "Legend",
        "Panel",
        "Style",
        "Surface",
    ]


@pytest.mark.parametrize("spec", FIGURE_SPECS, ids=lambda p: p.stem)
def test_every_documented_figure_builds_the_record_its_yaml_loads(spec):
    """Every figure the documentation shows in YAML and Python is one record in both, so the two tabs cannot drift."""
    built, loaded = _built(spec, dm.Figure)
    assert built == loaded
