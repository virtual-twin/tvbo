"""An analysis's fingerprint digests the slots its declaration sets, so a slot added to `Analysis` leaves the fingerprint of every declaration that does not set it unchanged, and setting the slot changes it.

A slot that is empty (`None`, an empty list or mapping) or at its default is left out at every depth, so the digest of a declaration does not depend on which slots the datamodel happens to offer.
"""

from typing import Any

import pydantic

from tvbo.run.study.manifest import analysis_fingerprint
from tvbo.specify.datamodel import Analysis

PROBE = {"name": "a", "equation": {"rhs": "x"}, "apply_on_dimension": "node"}
"""An equation analysis mapped over `node` that sets no slot added since."""

PROBE_FINGERPRINT = "1d0654d38d5c6a9a"
"""The fingerprint of :data:`PROBE`, pinned so a later slot that changes it is caught."""


def test_the_fingerprint_of_a_declaration_is_pinned():
    assert analysis_fingerprint(Analysis(**PROBE)) == PROBE_FINGERPRINT


def test_a_slot_the_declaration_does_not_set_leaves_the_fingerprint_unchanged():
    """`Analysis` as it was without `coords`, and `Analysis` with a slot added after it, digest one declaration alike."""
    fields = {k: (f.annotation, f) for k, f in Analysis.model_fields.items() if k != "coords"}
    without_coords = pydantic.create_model("Analysis", __config__=Analysis.model_config, **fields)
    later = pydantic.create_model("Analysis", __base__=Analysis, later_slot=(Any, None), later_list=(list, []))
    analysis = Analysis(**PROBE)
    assert (
        analysis_fingerprint(without_coords.model_construct(**{k: getattr(analysis, k) for k in fields})) == PROBE_FINGERPRINT
    )
    assert analysis_fingerprint(later(**PROBE)) == PROBE_FINGERPRINT


def test_setting_a_new_slot_changes_the_fingerprint():
    with_coords = Analysis(**PROBE, coords={"node": {"equation": {"rhs": "arange(3)"}}})
    over_cells = Analysis(**{**PROBE, "apply_on_dimension": ["node", "w"]})
    assert len({analysis_fingerprint(a) for a in (Analysis(**PROBE), with_coords, over_cells)}) == 3


def test_an_argument_holding_an_array_is_digested():
    """An argument's `value` may be an array, which compares to a slot's default elementwise; the fingerprint compares only a scalar to its slot's default, every default being a scalar or empty."""
    import numpy as np

    analysis = Analysis(name="a", equation={"rhs": "x"}, arguments={"x": {"value": np.arange(3)}})
    assert len(analysis_fingerprint(analysis)) == 16


def test_where_tvbo_keeps_a_function_is_not_digested_and_a_study_s_own_module_is():
    def digest(module, name="fit"):
        return analysis_fingerprint(Analysis(name="a", callable={"name": name, "module": module}))

    assert digest("tvbo.analysis.statistics") == digest("tvbo.run.analysis.statistics.grids")
    assert digest("tvbo.run.analysis.statistics", "mean") != digest("tvbo.run.analysis.statistics")
    assert len({digest(module) for module in ("code.fits", "code.other_fits", "tvbo_study.fits", "tvbo.fits")}) == 4
