"""A tuning loop hands its monitors one short window at a time, so a monitor that reads history from before its window, a kernel's past or an observer's states, has to carry it from one window to the next.

Which monitors carry is decided once, where the observation template gives a class `open_warmup` and `carry_warmup`, and the loop holds exactly those to it: it carries for each of them unconditionally and refuses a monitor passed in their place that cannot, instead of skipping the carry whenever the monitor happens to lack the method. That silent skip left a streaming BOLD convolving each in-loop sample against an empty ring.
"""

import re

import pytest
import yaml

from tvbo.classes.experiment import SimulationExperiment
from tvbo.specify.sources.origin import loading_from

pytestmark = pytest.mark.backend_tvboptim

_FIC_EIB = "tvbo/explore/database/experiments/EI_Tuning_FIC_EIB_Optimization.yaml"


def _render(kernel_duration=None, bold=None):
    """The FIC recipe rendered for tvboptim, its HRF kernel spanning *kernel_duration* ms when given, and its `bold` observation replaced by *bold* when given."""
    with open(_FIC_EIB) as handle:
        data = yaml.safe_load(handle)
    if kernel_duration is not None:
        data["functions"]["hrf_kernel"]["arguments"]["duration"]["value"] = kernel_duration
    if bold is not None:
        data["observations"]["bold"] = {"source": data["observations"]["bold"]["source"], **bold}
    with loading_from(_FIC_EIB) as source:
        experiment = SimulationExperiment.from_dict(data)
        experiment._source_file = source
    return experiment.render_code("tvboptim")


def _guards(code):
    """The refusals of a `bold` monitor unable to carry its history, each naming the three methods carrying takes."""
    return re.findall(
        r"if not all\(\s*hasattr\(_bold_monitor, _method\)\s*for _method in \(\"open_warmup\", \"carry_warmup\", \"cold\"\)",
        code,
    )


def test_a_tuning_loop_carries_its_bold_every_window_and_refuses_a_monitor_that_cannot():
    code = _render()
    assert "_bold_monitor = _bold_monitor.carry_warmup(result)" in code
    assert "_bold_monitor = _bold_monitor.open_warmup(n_nodes)" in code
    assert _guards(code)


def test_a_tvb_bold_without_a_declared_warmup_is_refused_in_a_loop_rather_than_opened_on_zeros():
    """The curated TVB BOLD convolves with a 20 s kernel and its reference declares no warm-up, so the wrapper cannot carry one: the loop refuses it rather than open every window on an empty history."""
    code = _render(bold={"iri": "tvbo:observation_models/BOLD_TVB", "period": 1000.0})
    assert "_ExtTVBBold(" in code and _guards(code)


def test_a_monitor_built_without_memory_is_not_held_to_carrying_it():
    """A kernel whose support is shorter than one integration step gets a class with no warm-up, and the loop asks none of it."""
    code = _render(kernel_duration=1.0)
    assert "def carry_warmup" not in code
    assert not _guards(code)
    assert "_bold_monitor.open_warmup" not in code and "_bold_monitor.carry_warmup" not in code
