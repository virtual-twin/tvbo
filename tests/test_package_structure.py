"""The package's shape: its short names, its stages and the generated classes they start from."""

import inspect
from pathlib import Path

import pytest

import tvbo
from tvbo.specify import datamodel as dm

PACKAGE = Path(tvbo.__file__).parent
STAGES = ["explore", "specify", "generate", "run", "report", "share"]
"""The package's folders in the order of a study; a stage builds on those before it."""


@pytest.mark.parametrize("name", tvbo.__all__)
def test_a_short_name_is_the_object_its_module_defines(name):
    assert getattr(tvbo, name) is not None
    if name in tvbo._LAZY_IMPORTS:
        module, defined_as = tvbo._LAZY_IMPORTS[name]
        assert (PACKAGE / module.lstrip(".").replace(".", "/")).with_suffix(".py").is_file() or (
            PACKAGE / module.lstrip(".").replace(".", "/")
        ).is_dir()
        assert defined_as in {name, "DATABASE_ROOT", "BrainAtlas", "Dynamics"}


def test_the_folders_are_the_stages_and_what_serves_them_all():
    folders = {path.name for path in PACKAGE.iterdir() if path.is_dir() and path.name != "__pycache__"}
    assert folders == {*STAGES, "common", "api", "cli", "skills"}
    assert {path.name for path in PACKAGE.glob("*.py")} == {"__init__.py"}


class TestDatamodel:
    """Verify datamodel module structure and key classes."""

    EXPECTED_SCHEMA_CLASSES = [
        "Dynamics",
        "Coupling",
        "Network",
        "Parameter",
        "Equation",
        "StateVariable",
        "Node",
        "Edge",
        "Integrator",
        "Noise",
        "Parcellation",
        "BrainAtlas",
        "Matrix",
    ]

    @pytest.mark.parametrize("cls_name", EXPECTED_SCHEMA_CLASSES)
    def test_schema_class_exists(self, cls_name):
        assert hasattr(dm, cls_name), f"tvbo_datamodel should have class '{cls_name}'"

    def test_namespace_size_bounded(self):
        """Datamodel namespace shouldn't leak unbounded internals.

        Bounded on the *non-schema* names, not the total. The generated module's classes and enums are its entire purpose and grow whenever the schema does — 264 of them today against the 253 total this bound was written for — so a cap on the total fires on the next legitimate class and teaches the reader to raise the number rather than look at what grew. What pollution would actually look like is generator internals: leaked modules, typing aliases, stray constants.
        """
        public = [n for n in dir(dm) if not n.startswith("_")]
        boilerplate = sorted(n for n in public if not inspect.isclass(getattr(dm, n)))
        modules = [
            n for n in boilerplate if inspect.ismodule(getattr(dm, n)) and not getattr(dm, n).__name__.startswith("tvbo.")
        ]
        assert len(boilerplate) < 60, f"tvbo_datamodel leaks {len(boilerplate)} non-class public names: {boilerplate}"
        assert len(modules) <= 2, f"tvbo_datamodel leaks modules: {modules}"
