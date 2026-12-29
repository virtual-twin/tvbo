"""Draws the result of a continuation (`tvbo.run.results.continuation.BifurcationResult`), in the same marks whichever tool ran it: the diagram of one parameter, the curves in two, both in three dimensions, and the course of the model beside them."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from tvbo.report.plot.utils import use_tvbo_style
from tvbo.run.results.continuation import label_tokens, of_kind
from tvbo.specify.elaboration.continuations import special_point_code

STABLE, UNSTABLE, CYCLE, CYCLE_SURFACE = "#000000", "#888888", "#2a788e", "#22a884"
"""The colours of an equilibrium, stable and unstable in three dimensions, of the lines of a periodic orbit and of the area it covers."""

SPECIAL_POINTS = {
    "LP": ("o", "#414487", "LP"),
    "HB": ("o", "#440154", "Hopf"),
    "BP": ("s", "#414487", "BP"),
    "PD": ("^", "#22a884", "PD"),
    "TR": ("*", "#fde725", "Torus"),
    "CP": ("D", "#fde725", "Cusp"),
    "GH": ("^", "#7ad151", "GH"),
    "BT": ("s", "#2a788e", "BT"),
    "ZH": ("v", "#22a884", "ZH"),
    "HH": ("p", "#7ad151", "HH"),
}
"""Canonical code of a special point → its marker, colour and label."""

CYCLE_POINTS = {
    "LP": ("o", "purple", "LC LP"),
    "PD": ("^", "cyan", "LC PD"),
    "TR": ("*", "yellowgreen", "LC TR"),
    "BP": ("s", "#414487", "LC BP"),
}
"""The same on a branch of periodic orbits."""

CURVES = {"fold": "#414487", "hopf": "#440154", "bp": "#414487"}
"""The kind of special point a curve in two parameters is made of → its colour."""


def plot_diagram(result, ax=None, ICS=None, VOI=None, save=None, types=None, **line):
    """The branches of *result* against the parameter they were continued in: the equilibria, solid where stable, their special points, and the area between the highest and the lowest value of each periodic orbit.

    Args:
        result: The result of the continuation.
        ax: The axes to draw on; a new figure by default.
        ICS: The label of the parameter, by default its name.
        VOI: The variable drawn, or an expression of several; the first state variable by default.
        save: A file to write the figure to.
        types: The kinds of special point to mark, every kind by default.
        **line: Matplotlib's keywords of the branch lines, over their own.

    Returns:
        The axes drawn on.
    """
    use_tvbo_style()
    ax = ax or plt.subplots(figsize=(4.5, 3.5))[1]
    variable = VOI or first_variable(result)
    _branch(ax, result, variable, **line)
    _points(ax, result, variable, SPECIAL_POINTS, types)
    for orbit in result.periodic_orbits:
        top, bottom = f"max_{variable}", f"min_{variable}"
        if not orbit.n_steps:
            continue
        if top in orbit.branch:
            course, highest, lowest = (orbit.branch[name].values for name in ("param", top, bottom))
            _once(ax, ax.fill_between, course, lowest, highest, color=CYCLE_SURFACE, alpha=0.15, label="PO envelope", zorder=0)
            for edge in (lowest, highest):
                ax.plot(course, edge, "-", color=CYCLE, linewidth=0.8, alpha=0.6)
            _points(ax, orbit, top, CYCLE_POINTS, types)
        elif variable in orbit.branch:
            _branch(ax, orbit, variable, of="LC", **line)
            _points(ax, orbit, variable, CYCLE_POINTS, types)
    return _finished(ax, ICS or result.ICS, variable, save)


def plot_curves(result, ax=None, ICS=None, ICS2=None, save=None):
    """The curves of special points *result* was continued to in two parameters, the one of its equilibria on the horizontal axis, labelled *ICS*, and the second on the vertical, labelled *ICS2*, with the special points of each. The other arguments are those of `plot_diagram`."""
    use_tvbo_style()
    ax = ax or plt.subplots(figsize=(4.5, 3.5))[1]
    for curve in _drawn(result.codim2_curves):
        x, y = curve.branch["param"].values, curve.branch["param2"].values
        _once(ax, ax.plot, x, y, "-", color=CURVES.get(curve.source, "#555555"), linewidth=1.5, label=_curve_label(curve))
        _curve_points(ax, curve, x, y)
    return _finished(ax, ICS or result.ICS, ICS2 or result.codim2_curves[0].second, save)


def plot_3d(result, ax=None, ICS=None, ICS2=None, VOI=None, save=None, n_orbit_samples=40):
    """The diagram of *result* in three dimensions: the parameter, the second parameter of its curves and the variable *VOI*. The equilibria run at the model's own value of the second parameter, each periodic orbit is a loop around them, a second state variable its extent across, and the curves lie where both parameters put them. *n_orbit_samples* is how many orbits of a branch are drawn; the other arguments are those of `plot_diagram`."""
    use_tvbo_style()
    ax = ax or plt.figure(figsize=(7.2, 5.5)).add_subplot(111, projection="3d")
    _plain_panes(ax)
    variable = VOI or first_variable(result)
    centre, _ = _second_axis(result)
    if result.n_steps:
        course, value, stable = _course(result, variable)
        for steps in _stretches(stable):
            held = bool(stable[steps[0]])
            look = {
                "linestyle": "-" if held else "--",
                "color": STABLE if held else UNSTABLE,
                "linewidth": 1.5 if held else 0.9,
            }
            label = "Stable eq." if held else "Unstable eq."
            _once(
                ax, ax.plot, course[steps], np.full(len(steps), centre), value[steps], alpha=0.9, zorder=5, label=label, **look
            )
        if "specialpoint" in result.branch:
            for step in np.flatnonzero(of_kind(result.branch["specialpoint"].values, "hopf")):
                _mark(ax, (course[step], centre, value[step]), SPECIAL_POINTS["HB"], size=40)
    for orbit in _drawn(result.periodic_orbits):
        tube = _tube(result, orbit, variable, n_orbit_samples)
        if tube is not None:
            _surface(ax, *tube)
        elif f"max_{variable}" in orbit.branch:
            for edge in (f"max_{variable}", f"min_{variable}"):
                x, z = orbit.branch["param"].values, orbit.branch[edge].values
                _once(ax, ax.plot, x, np.full(len(x), centre), z, color=CYCLE, linewidth=0.9, alpha=0.6, label="PO envelope")
    for curve in _drawn(result.codim2_curves):
        x, y = curve.branch["param"].values, curve.branch["param2"].values
        z = curve.branch[variable].values if variable in curve.branch else np.zeros(curve.n_steps)
        look = {"color": CURVES.get(curve.source, "#555555"), "linewidth": 1.8, "zorder": 8}
        _once(ax, ax.plot, x, y, z, "-", label=_curve_label(curve), **look)
        _curve_points(ax, curve, x, y, z)
    second = ICS2 or next((curve.second for curve in result.codim2_curves), None) or _across(result, variable) or "param2"
    for setter, label in zip(
        (ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), (ICS or result.ICS, second, variable), strict=True
    ):
        setter(label, fontsize=8, labelpad=6)
    ax.view_init(elev=25, azim=-55)
    ax.legend(framealpha=0, edgecolor="none", fontsize=7, loc="upper left", borderpad=0.5)
    if save:
        ax.get_figure().savefig(save, dpi=500, bbox_inches="tight")
    return ax


def animate(
    result,
    dynamics,
    parameter,
    values,
    *dims,
    kind="phaseplane",
    VOI=None,
    interval=80,
    figsize=(11, 4.8),
    title_fmt="{name} = {value:+.2f}",
    marker_kwargs=None,
    orbit_kwargs=None,
    **options,
):
    """The *dynamics* as *parameter* takes each of *values*, beside `plot_3d` of *result*, on which a marker and the periodic orbit at that value move along.

    Args:
        result: The result of the continuation in *parameter*.
        dynamics: The model drawn on the left.
        parameter: The parameter that changes from frame to frame.
        values: Its value in each frame.
        *dims: What the left panel draws (`tvbo.report.plot.dynamics.plot_dynamics`).
        kind: The kind of the left panel.
        VOI: The variable on the vertical axis of the diagram.
        interval: How long a frame stands, in ms.
        figsize: The size of the figure.
        title_fmt: The title of each frame, given its ``name`` and ``value``.
        marker_kwargs: Matplotlib's keywords of the marker, over its own.
        orbit_kwargs: The keywords of the periodic orbit in the left panel.
        **options: The other keywords of `plot_dynamics`.

    Raises:
        ValueError: *dynamics* declares no *parameter*.
    """
    from matplotlib.animation import FuncAnimation

    from tvbo.report.plot.dynamics import plot_dynamics

    if parameter not in dynamics.parameters:
        raise ValueError(f"parameter {parameter!r} not in dynamics (available: {list(dynamics.parameters)})")
    variable = VOI or first_variable(result)
    plane = ([str(dim) for dim in dims] or list(dynamics.state_variables))[:2]
    model = dynamics.copy()
    figure = plt.figure(figsize=figsize)
    left, right = figure.add_subplot(1, 2, 1), figure.add_subplot(1, 2, 2, projection="3d")
    plot_3d(result, ax=right, VOI=variable)
    course, height, _ = _course(result, variable)
    centre, _ = _second_axis(result)
    marker = right.scatter(
        course[:1],
        [centre],
        height[:1],
        **{"s": 80, "color": "red", "edgecolors": "white", "zorder": 20, **(marker_kwargs or {})},
    )
    (ring,) = right.plot([], [], [], "-", color="red", linewidth=2.0, zorder=21, alpha=0.95)

    def frame(value):
        left.clear()
        model.parameters[parameter].value = float(value)
        plot_dynamics(model, *dims, kind=kind, ax=left, **options)
        left.set_title(title_fmt.format(name=parameter, value=float(value)), color="red")
        marker._offsets3d = ([value], [centre], [height[np.abs(course - value).argmin()]])
        orbit, step = _orbit_at(result, value)
        ring.set_data_3d([], [], [])
        if orbit is not None:
            _, x, y, z = _tube(result, orbit, variable, steps=[step])
            ring.set_data_3d(x[0], y[0], z[0])
            if len(plane) == 2:
                line = (orbit.orbit_profiles[step][:, result.states.index(name)] for name in plane)
                left.plot(*line, **{"color": "red", "lw": 2.0, "alpha": 0.95, "zorder": 11, **(orbit_kwargs or {})})
        return left, marker, ring

    film = FuncAnimation(figure, frame, frames=list(values), interval=interval, blit=False)
    plt.close(figure)
    return film


def first_variable(result) -> str:
    """The variable *result* is drawn by where none is asked for: its first state variable, else the first quantity it records that is not of the continuation itself."""
    if result.states:
        return result.states[0]
    own = {"param", "param2", "stable", "specialpoint", "branch_id", "itnewton", "itlinear", "ds", "n_unstable", "n_imag"}
    return next(
        name
        for name in result.branch.data_vars
        if name not in {*own, result.ICS, result.second} and not name.startswith("sp_")
    )


def _drawn(branches) -> list:
    """Those of *branches* that hold a step."""
    return [branch for branch in branches if branch.n_steps]


def _once(ax, draw, *data, label=None, **look):
    """*draw* the *data* on *ax*, under *label* unless something drawn before carries it."""
    return draw(*data, label=None if label in ax.get_legend_handles_labels()[1] else label, **look)


def _course(result, variable):
    """The parameter, *variable* and the stability of every step of *result*."""
    stable = result.branch["stable"].values.astype(bool) if "stable" in result.branch else np.ones(result.n_steps, dtype=bool)
    return result.branch["param"].values, result.values(variable), stable


def _stretches(*marks) -> list[np.ndarray]:
    """The runs of steps over which none of *marks* changes."""
    changes = np.any([np.diff(np.asarray(mark, dtype=int)) != 0 for mark in marks], axis=0)
    return np.split(np.arange(len(marks[0])), np.flatnonzero(changes) + 1)


def _branch(ax, result, variable, of="FP", **line) -> None:
    """The line of *result*, a branch *of* fixed points or limit cycles, solid where it is stable, dotted where not."""
    if not result.n_steps:
        return
    course, value, stable = _course(result, variable)
    parts = [result.branch["branch_id"].values] if "branch_id" in result.branch else []
    look = {"color": STABLE if of == "FP" else CYCLE, "linewidth": line.pop("lw", 1.5), "zorder": 5}
    for steps in _stretches(stable, *parts):
        held = bool(stable[steps[0]])
        style = {**look, "linestyle": "-" if held else ":", "label": f"{'Stable' if held else 'Unstable'} {of}", **line}
        _once(ax, ax.plot, course[steps], value[steps], **style)


def _points(ax, result, variable, marks: dict, types=None) -> None:
    """The special points of *result* that *marks* draws, of the kinds *types* where any are named."""
    if "specialpoint" not in result.branch:
        return
    wanted = set(marks) if types is None else {special_point_code(kind) for kind in types}
    course, value = result.branch["param"].values, result.values(variable)
    for step, label in enumerate(result.branch["specialpoint"].values):
        for code in map(special_point_code, label_tokens(label)):
            if code in marks and code in wanted:
                _mark(ax, (course[step], value[step]), marks[code], size=64)


def _curve_points(ax, curve, *position) -> None:
    """The special points of *curve* at their *position*, the coordinates of every step."""
    if "specialpoint" in curve.branch:
        for step, label in enumerate(curve.branch["specialpoint"].values):
            for code in map(special_point_code, label_tokens(label)):
                if code in SPECIAL_POINTS:
                    _mark(ax, [axis[step] for axis in position], SPECIAL_POINTS[code], size=45)


def _mark(ax, at, mark, size) -> None:
    """The special point *mark*, its marker, colour and label, *at* one place."""
    marker, colour, label = mark
    look = {"marker": marker, "facecolors": colour, "edgecolors": "white", "linewidths": 0.8, "zorder": 50}
    _once(ax, ax.scatter, *([coordinate] for coordinate in at), s=size, label=label, **look)


def _curve_label(curve) -> str:
    return f"{(curve.source or 'special point').capitalize()} curve"


def _across(result, variable) -> str | None:
    """The state variable a periodic orbit of *result* extends by across the diagram of *variable*, None where there is no other."""
    return next((name for name in result.states if name != variable), None)


def _second_axis(result) -> tuple[float, float]:
    """Where on the axis of the second parameter the equilibria of *result* run, the model's own value of it, else the middle of its curves, else 0, and how far that axis reaches."""
    curves = _drawn(result.codim2_curves)
    reached = np.concatenate([curve.branch["param2"].values for curve in curves]) if curves else np.zeros(1)
    second = curves[0].second if curves else None
    declared = getattr((getattr(result.model, "parameters", None) or {}).get(second), "value", None)
    centre = float(np.median(reached) if declared is None else declared)
    return centre, float(np.ptp(reached)) or abs(centre) * 0.5 or 5.0


def _tube(result, orbit, variable, n=None, steps=None):
    """The periodic orbits of *orbit* as loops in the axes of `plot_3d`, ``(stable, x, y, z)``, each coordinate over ``[orbit, phase]``: *n* of them evenly along the branch, or those at *steps*. None where the orbits were not recorded or the model has one state variable."""
    across, profiles = _across(result, variable), orbit.orbit_profiles
    if across is None or profiles is None or variable not in result.states:
        return None
    profiles = np.asarray(profiles)
    recorded = np.flatnonzero(np.isfinite(profiles).all(axis=(1, 2)))
    if steps is None:
        steps = recorded[np.unique(np.linspace(0, len(recorded) - 1, min(n, len(recorded))).round().astype(int))]
    if not len(steps):
        return None
    centre, reach = _second_axis(result)
    extent = profiles[recorded][:, :, result.states.index(across)]
    y = (profiles[steps][:, :, result.states.index(across)] - extent.mean()) / (np.ptp(extent) or 1.0) * reach * 0.15 + centre
    x = np.repeat(orbit.branch["param"].values[steps][:, None], profiles.shape[1], axis=1)
    return _course(orbit, "param")[2][steps], x, y, profiles[steps][:, :, result.states.index(variable)]


def _surface(ax, stable, x, y, z) -> None:
    """The loops of a `_tube` as a surface, a grid of lines where they are unstable, with some of them drawn out."""
    for loops in _stretches(stable):
        if len(loops) < 2:
            continue
        sheet = [axis[loops[0] : loops[-1] + 1] for axis in (x, y, z)]
        if stable[loops[0]]:
            ax.plot_surface(*sheet, alpha=0.25, color=CYCLE, edgecolor="none", zorder=3, rasterized=True)
        else:
            lines = {"rstride": max(1, len(loops) // 6), "cstride": max(1, x.shape[1] // 8), "linewidth": 0.6}
            ax.plot_wireframe(*sheet, alpha=0.5, color=CYCLE, zorder=3, rasterized=True, **lines)
    for loop in range(0, len(x), max(1, len(x) // 8)):
        look = {"color": CYCLE, "linewidth": 0.5, "alpha": 0.4, "zorder": 4}
        _once(ax, ax.plot, x[loop], y[loop], z[loop], label="Periodic orbit", **look)


def _orbit_at(result, value):
    """The branch of *result* that holds a recorded periodic orbit at *value* of the parameter, and the step of the nearest one; ``(None, None)`` where none reaches it."""
    for orbit in _drawn(result.periodic_orbits):
        course = orbit.branch["param"].values
        if orbit.orbit_profiles is not None and course.min() <= value <= course.max():
            recorded = np.isfinite(orbit.orbit_profiles).all(axis=(1, 2))
            return orbit, int(np.where(recorded, np.abs(course - value), np.inf).argmin())
    return None, None


def _finished(ax, x, y, save=None):
    """*ax* with its labels and legend, written to *save* where one is named."""
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.legend(framealpha=0.9, edgecolor="none", fontsize=7)
    if save:
        ax.get_figure().savefig(save, dpi=500, bbox_inches="tight")
    return ax


def _plain_panes(ax) -> None:
    """Axes in three dimensions with pale panes, no grid and thin lines."""
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = True
        axis.pane.set_edgecolor("none")
        axis.pane.set_facecolor((0.97, 0.97, 0.97, 0.4))
        axis.line.set_linewidth(0.6)
        axis.line.set_color("#333333")
    ax.tick_params(axis="both", which="major", labelsize=7, length=3, width=0.6, pad=2, colors="#333333")
