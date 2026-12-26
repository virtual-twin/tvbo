"""`scripts/spec_gaps.py`: which reader a file counts as, and what it counts as read.

The script reads the schema with ``linkml_runtime``, which the build requirement ``linkml`` brings in and the installed package does not depend on; the ``Schema validation`` job, which installs it, runs these.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

pytest.importorskip("linkml_runtime")

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import spec_gaps  # noqa: E402


@pytest.mark.backend_core
@pytest.mark.parametrize(
    ("relative", "reader"),
    [
        ("tvbo/generate/backends/tvb/adapter.py", "tvb"),
        ("tvbo/generate/backends/tvb/tvbo-tvb-model.py.mako", "tvb"),
        ("tvbo/generate/backends/julia/model.py", "julia"),
        ("tvbo/generate/backends/jax/tvbo-jax-sim.py.mako", "jax"),
        ("tvbo/generate/backends/neuroml/smallscale/lowering.py", "neuroml"),
        ("tvbo/generate/printing/dfun.mako", "core"),
        ("tvbo/specify/sources/bids.py", "core"),
        ("tvbo/specify/methods/dynamics/__init__.py", "core"),
        ("scripts/ontology/gen_abox.py", "core"),
        ("tvbo/specify/datamodel/pydantic.py", None),
    ],
)
def test_each_file_reads_for_its_backend_or_for_every_backend(relative: str, reader: str | None):
    assert spec_gaps.reader_of(REPO / relative) == reader


@pytest.mark.backend_core
def test_a_name_in_a_docstring_is_not_a_read(tmp_path: pathlib.Path):
    module = tmp_path / "m.py"
    module.write_text(
        '"""Mentions documented_only."""\n\nPATTERN = r"^keyed_by_regex:"\n\n\ndef f(x):\n    return x.attribute_read, g(keyword_passed=1)\n'
    )

    assert {"keyed_by_regex", "attribute_read", "keyword_passed"} <= spec_gaps.names_in(module)
    assert "documented_only" not in spec_gaps.names_in(module)
