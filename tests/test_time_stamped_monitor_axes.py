"""A monitor observer that declares its output's time stamps reports one layout, ``[time, variable, node]``, wherever it is computed.

The materialised monitor wraps its samples as a solution, whose readout is its one variable; a swept cell folds the same reducer in-carry. Both must hand over the same axes, so that one `dims:` declaration, or none, describes the base run and every cell. The curated ``balloon_windkessel_bold`` is such an observer; ``subsample`` and the BOLD_Balloon observer, which declare no time stamps, keep ``[time, node]``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tvbo.classes.observation import Observation as CuratedObservation
from tvbo.datamodel import Integrator
from tvbo.templates.tvboptim.utils import reduction_dims, resolve_reduction

_SPEC = """
id: 1
dynamics:
  iri: tvbo:models/ReducedWongWangExcInh
network:
  number_of_nodes: 3
  nodes:
    - {id: 0, label: r0}
    - {id: 1, label: r1}
    - {id: 2, label: r2}
  edges:
    - {source: 0, target: 1, weight: 1.0}
    - {source: 2, target: 1, weight: 0.5}
integration: {method: Euler, duration: 4000.0, step_size: 1.0}
execution: {backend: tvboptim, precision: float64}
observations:
  bold:
    iri: tvbo:observation_models/balloon_windkessel_bold
    source: [S_e]
    period: 2000.0
DIMS
explorations:
  bold_pass:
    space:
      ReducedWongWangExcInh.G: {explored_values: [2.0]}
    record: [bold]
"""


class _Exp:
    """The integration grid the resolver reads, and nothing else."""

    def __init__(self, step_size=1.0):
        self.integration = Integrator(step_size=step_size)
        self.functions = {}
        self._source_file = None


@pytest.mark.parametrize(
    ("model", "dims"),
    [("balloon_windkessel_bold", ("time", "variable", "node")), ("BOLD_Balloon", ("time", "node"))],
)
def test_a_monitor_names_a_variable_axis_exactly_when_it_declares_time_stamps(model, dims):
    obs = CuratedObservation.from_db(model)
    obs.source = ["S_e"]
    obs.period = 2000.0
    assert reduction_dims(resolve_reduction(obs, _Exp())) == dims


def _labelled(value):
    """The labelled array of an observation, which a solution carries as its ``ys``."""
    return getattr(value, "ys", value)


@pytest.fixture(scope="module", params=["    dims: [time, variable, node]", ""], ids=["declared", "undeclared"])
def run(tmp_path_factory, request):
    from tvbo.classes.experiment import SimulationExperiment

    root = tmp_path_factory.mktemp("bold")
    spec = root / "bold.yaml"
    spec.write_text(_SPEC.replace("DIMS", request.param))
    return SimulationExperiment.from_file(str(spec)).run(format="tvboptim", results_root=str(root))


@pytest.mark.backend_tvboptim
def test_the_swept_cell_keeps_the_base_runs_axes(run):
    base = _labelled(run.observations["bold"])
    cell = _labelled(run.explorations["bold_pass"].observations["bold"])
    assert base.dims == ("time", "variable", "node")
    assert cell.dims[1:] == base.dims
    np.testing.assert_allclose(cell.values[0], base.values, rtol=1e-12)
