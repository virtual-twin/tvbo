"""The axes of every observation of an experiment, declared or followed."""

from typing import Any, NamedTuple

from tvbo.generate.backends.tvboptim.reductions import resolve_reduction
from tvbo.specify.elaboration.axis_calls import FREQUENCY
from tvbo.specify.elaboration.observation_axes import (
    aggregation_dims,
    followed_axes,
    monitor_dims,
    network_dims,
    observations_read,
    reduction_dims,
)
from tvbo.specify.elaboration.outputs import get_recorded_variable_names
from tvbo.specify.elaboration.pipeline import functions_by_name
from tvbo.specify.elaboration.shapes import EDGE_DIMS, NODE
from tvbo.specify.records import as_list, keyed_items, slot_of


def _analysis_dims(name: str, obs: Any, experiment: Any) -> dict[str, tuple]:
    """The outputs analysis observation *name* writes, with their axes: those :data:`ANALYSIS_OUTPUTS` gives its type, and for a ``gradient`` of a scalar with respect to one parameter that parameter's layout (:func:`tvbo.specify.elaboration.optimization.fitted_dims`)."""
    from types import SimpleNamespace

    analysis = slot_of(obs, "analysis")
    kind = str(slot_of(analysis, "type", "") or "")
    if kind in ANALYSIS_OUTPUTS:
        return {f"{name}{suffix}": d for suffix, d in ANALYSIS_OUTPUTS[kind].items()}
    wrt = [str(w) for w in as_list(slot_of(analysis, "wrt"))]
    if kind != "gradient" or len(wrt) != 1:
        return {}
    from tvbo.specify.datamodel import FreeParameter
    from tvbo.specify.elaboration.optimization import fitted_dims, fitted_parameters

    (entry,) = fitted_parameters(SimpleNamespace(name=name, free_parameters=[FreeParameter(parameter=wrt[0])]), experiment)
    return {name: fitted_dims(entry)}


class ObservationAxes(NamedTuple):
    """What :func:`observation_axes` follows: each observation's axis names, the axes each pipeline step reads as its input, and each step's :class:`LaidEquation`."""

    dims: dict[str, tuple]
    reads: dict[str, list]
    laid: dict[str, list]


def observation_axes(experiment: Any, reductions: dict[str, Any] | None = None) -> ObservationAxes:
    """Every observation's axis names, keyed by observation name, for each whose axes are known and are not a scalar's; for each observation with a pipeline the axes each of its steps reads as its input, ``None`` where unknown; and for each such observation each step's equation where its operands are laid by name (:class:`LaidEquation`), ``None`` for any other step.

    An observation's own ``dims:`` wins wherever it is declared. Otherwise :func:`reduction_dims` names the axes of its reduction, :func:`aggregation_dims` those of a post-scan aggregation, :func:`network_dims` those of a matrix bound from the network, :func:`monitor_dims` those of a TVB monitor, and :func:`_analysis_dims` those of each output an analysis writes. Every other observation is followed through the functions it computes (:func:`followed_axes`): from :data:`TRAJECTORY_DIMS` over the model trajectory, from its sources' axes when it derives from other observations, each argument carrying the axes of what it binds, a recorded model variable its own column of the window, ``(time, node)``. A step nothing here can follow leaves the observation absent, for its author to declare.

    Every pipeline and equation is followed once, after every observation it reads (:func:`observations_read`), so another observation can read its named outputs and the code renders each equation step on the axes of what it reads, its operands combined by name as they are followed here (:func:`laid_equation`); one met again along a cycle reads as unknown. Where a declared observation's axes are followed, their rank must be the declaration's: a declaration names the axes, it cannot add or drop one, and one that does is refused here, naming the observation and both, rather than when its value is labelled after the run. A step or an equation the follower refuses raises, naming its observation, whether or not the observation's axes are declared.

    *reductions* is :func:`resolve_reductions` of the same experiment, for a caller that already holds it; without it each undeclared observation's reduction is resolved here.
    """
    obs_by_name = {str(n): o for n, o in keyed_items(slot_of(experiment, "observations"), "observations")}
    functions = functions_by_name(experiment)
    declared = {n: tuple(str(x) for x in d) for n, o in obs_by_name.items() if (d := as_list(slot_of(o, "dims")))}
    known: dict[str, Any] = dict(declared)
    for n, o in obs_by_name.items():
        known.update({k: v for k, v in _analysis_dims(n, o, experiment).items() if k not in declared})
        if n in declared:
            continue
        d = (
            reduction_dims(reductions.get(n) if reductions is not None else resolve_reduction(o, experiment))
            or aggregation_dims(o, obs_by_name)
            or network_dims(o)
            or monitor_dims(o)
        )
        if d:
            known[n] = d
    followed = [
        n
        for n, o in obs_by_name.items()
        if n not in known or as_list(slot_of(o, "pipeline")) or slot_of(o, "equation") is not None
    ]
    variables = get_recorded_variable_names(slot_of(experiment, "dynamics"), experiment)[2]
    env: dict[str, Any] = {**dict.fromkeys(variables, ("time", "node")), **known}
    leaves: dict[str, Any] = {}
    reads: dict[str, list] = {}
    laid: dict[str, list] = {}

    def follow(n: str) -> None:
        """Follow observation *n* after every followed observation it reads."""
        if n in leaves:
            return
        leaves[n] = None
        refs = observations_read(obs_by_name[n], obs_by_name, functions)
        for ref in (r for r in followed if r in refs):
            follow(ref)
        leaves[n] = followed_axes(n, obs_by_name[n], obs_by_name, env, functions, reads, laid)
        if n not in known:
            env[n] = leaves[n]

    for n in followed:
        follow(n)
    for n, d in leaves.items():
        if n in declared and d is not None and len(d) != len(declared[n]):
            raise ValueError(
                f"Observation {n!r} declares dims {declared[n]}, {len(declared[n])} axis/axes, but what it computes is followed to {d}, {len(d)}; correct its `dims:` to name the axes it returns."
            )
    return ObservationAxes({n: tuple(d) for n in [*known, *followed] if (d := env.get(n))}, reads, laid)


def observation_dims(experiment: Any, reductions: dict[str, Any] | None = None) -> dict[str, tuple]:
    """Every observation's axis names, keyed by observation name, for each whose axes are known and are not a scalar's (:func:`observation_axes`)."""
    return observation_axes(experiment, reductions).dims


ANALYSIS_OUTPUTS = {
    "lyapunov": {"": ("exponent",), "_xi": (NODE,)},
    "covariance": {"": EDGE_DIMS},
    "psd": {"": (FREQUENCY, NODE)},
    "stability": {"": ()},
    "fisher": {"": ("intensity_step",), "_profile": ("intensity", NODE)},
    "finite_difference": {"": ()},
}
"""The outputs each analysis type writes (:func:`render_analysis_observations`), by the suffix each adds to the analysis's name, with their axes. A Lyapunov analysis writes its leading exponents and the per-node profile of its leading Lyapunov vector; a Fisher analysis writes the information between every two neighbouring stimulus intensities and, where it declares a ``profile``, that variable per node at each intensity. A ``gradient`` has the layout of the parameter it is taken for (:func:`_analysis_dims`)."""
