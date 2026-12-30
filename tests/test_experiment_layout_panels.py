"""Each panel of an experiment's overview is drawn into the axes the layout gives it."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from tvbo.report.plot.experiment_layout import _auto_experiment_panels, _render_experiment_panel
from tvbo.run.results.exploration import ExplorationResult
from tvbo.run.results.optimization import OptimizationResult
from tvbo.specify.pytree import Bunch


class Ran:
    """An experiment whose run gives one fit, one sweep of time courses and one tuning algorithm."""

    fit = OptimizationResult(name="fit", state=None, history={"loss": Bunch(save=np.asarray([2.0, 1.0]))})
    sweep = ExplorationResult(name="sweep", results=np.zeros((2, 5)), axes=[("k", [0.1, 0.2])], dims=("time",), dt=0.1)
    result = Bunch(
        name="Ran",
        integration=None,
        explorations={"sweep": sweep},
        optimizations={"fit": fit},
        algorithms={"tune": object()},
        continuations={},
    )

    def run(self, **_):
        return self.result


@pytest.mark.parametrize(("kind", "name"), [("optimization", "fit"), ("exploration", "sweep")])
def test_a_panel_draws_into_the_axes_it_is_given(kind, name):
    figure, (ax, beside) = plt.subplots(1, 2)
    before = plt.get_fignums()
    _render_experiment_panel(Ran(), {"kind": kind, "name": name}, ax, {})
    assert ax.lines and not beside.lines
    assert plt.get_fignums() == before, "the panel made or closed a figure"
    plt.close(figure)


def test_an_overview_names_only_panels_that_can_be_drawn():
    kinds = {panel["kind"] for panel in _auto_experiment_panels(Ran.result).values()}
    assert {"optimization", "exploration"} <= kinds and "algorithm" not in kinds
