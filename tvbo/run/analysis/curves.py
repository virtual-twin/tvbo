"""Curves in a plane and along a scanned parameter: the implementations behind the curated functions ``CurveDistance``, ``HysteresisScan``, ``ScanAgreement``, ``SpecialPoints``, ``BranchByStability`` and ``ZeroCrossing``.

A continuation branch, a fold curve in the plane of two parameters, an adiabatic up-and-down scan and a timing curve over a parameter count are each a sequence of points, stored as arrays along one dimension (``step`` for a branch). The functions here read them as stored, NumPy on labelled or bare arrays, and return a labelled array or a mapping of them, which an analysis stores under its own name or one variable per key.
"""

from __future__ import annotations

import numpy as np

SCALES = ("linear", "log")
"""The scales a crossing is interpolated on: the abscissa as it is, or its logarithm."""


def _finite_points(x, y) -> np.ndarray:
    """The points ``(x, y)`` where both coordinates are finite, as an ``(n, 2)`` array in their order."""
    points = np.column_stack([np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()])
    return points[np.isfinite(points).all(axis=1)]


def _nearest_on_polyline(points: np.ndarray, vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each of *points*: its distance to the polyline through *vertices* and the nearest point of the polyline, both ``(n, 2)`` arrays of coordinates."""
    a, b = vertices[:-1], vertices[1:]
    ab = b - a
    length2 = np.maximum((ab**2).sum(1), 1e-300)
    p = points[:, None, :]
    t = np.clip(((p - a) * ab).sum(2) / length2, 0.0, 1.0)
    nearest = a + t[..., None] * ab
    distance = np.sqrt(((p - nearest) ** 2).sum(2))
    k = distance.argmin(1)
    rows = np.arange(len(k))
    return distance[rows, k], nearest[rows, k]


def _chord_sag(vertices: np.ndarray) -> float:
    """The largest distance of a polyline's vertex from the chord joining its two neighbours, 0 for a polyline of one segment."""
    if len(vertices) < 3:
        return 0.0
    a, b, c = vertices[:-2], vertices[1:-1], vertices[2:]
    ac = c - a
    t = np.clip(((b - a) * ac).sum(1) / np.maximum((ac**2).sum(1), 1e-300), 0.0, 1.0)
    return float(np.sqrt(((b - (a + t[:, None] * ac)) ** 2).sum(1)).max())


def curve_distance(x, y, ref_x, ref_y) -> dict:
    """How far the points of a reference curve lie from a curve sampled as a polyline, both in the plane of the same two quantities.

    The curve is the polyline through the points ``(x, y)`` in their order, and the reference is the point list ``(ref_x, ref_y)``; a point with a non-finite coordinate is left out of either. Both axes are divided by the reference's range on that axis, so neither dominates. Each reference point's distance is its distance to the nearest point of the polyline. ``max_dx`` and ``max_dy`` are the offsets of the farthest reference point from that nearest point, in the axes' own units. ``chord_sag`` is the largest distance of a vertex of the polyline from the chord joining its two neighbours, in the scaled plane, 0 for a polyline of one segment: how far the polyline bends between its samples. It bounds how far the sampled curve strays from the polyline only where the samples are evenly spaced along a curve of slowly varying curvature; a long segment beside a short one can hide a bulge far larger than the sag. A curve or reference of fewer than two finite points is refused, and so is a reference that spans no range along an axis, which leaves that axis no scale.

    Returns:
        ``max_distance`` and ``rms`` of the reference points' distances in the scaled plane, ``max_dx``, ``max_dy``, ``n``, the number of reference points, and ``chord_sag``.
    """
    reference, curve = _finite_points(ref_x, ref_y), _finite_points(x, y)
    for key, points in (("the curve", curve), ("the reference", reference)):
        if len(points) < 2:
            raise ValueError(
                f"{key} has fewer than two finite points ({len(points)}); a distance between curves needs a line."
            )
    scale = np.ptp(reference, axis=0)
    flat = [axis for axis, size in zip("xy", scale, strict=True) if size == 0]
    if flat:
        raise ValueError(
            f"the reference spans no range along {flat[0]}, which leaves that axis no scale to divide by; a reference curve varies along both axes."
        )
    distance, nearest = _nearest_on_polyline(reference / scale, curve / scale)
    worst = int(distance.argmax())
    offset = np.abs(reference[worst] - nearest[worst] * scale)
    return {
        "max_distance": float(distance.max()),
        "rms": float(np.sqrt(np.mean(distance**2))),
        "max_dx": float(offset[0]),
        "max_dy": float(offset[1]),
        "n": int(len(reference)),
        "chord_sag": _chord_sag(curve / scale),
    }


def _scan_legs(x, y):
    """An up-and-down scan as a ``(leg, x)`` array on *x* rounded to six decimals: the values up to the first largest *x* are the ``up`` leg and the rest the ``down`` leg, so a turning point listed once belongs to ``up`` and leaves ``down`` empty there."""
    import xarray as xr

    x, y = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    turn = int(np.argmax(x))
    x = np.round(x, 6)
    legs = xr.DataArray(
        np.full((2, np.unique(x).size), np.nan), dims=["leg", "x"], coords={"leg": ["up", "down"], "x": np.unique(x)}
    )
    legs.loc["up", x[: turn + 1]] = y[: turn + 1]
    legs.loc["down", x[turn + 1 :]] = y[turn + 1 :]
    return legs


def _jump(values: np.ndarray, grid: np.ndarray, rising: bool) -> float:
    """The *x* at which a leg's largest absolute step between neighbouring finite points arrives, the higher *x* of the pair when *rising* and the lower otherwise; NaN for a leg of fewer than two finite points."""
    keep = np.isfinite(values)
    if keep.sum() < 2:
        return np.nan
    at, steps = grid[keep], np.abs(np.diff(values[keep]))
    k = int(np.argmax(steps))
    return float(at[k + 1] if rising else at[k])


def _finite(values: np.ndarray) -> np.ndarray:
    """A leg's values at the points where it has one, in the order of the axis."""
    return values[np.isfinite(values)]


def _scanned(y, x):
    """*x*, or where it is not given the coordinate of the one dimension *y* runs along, which a stored scan carries as the scanned values."""
    if x is not None:
        return x
    if getattr(y, "ndim", None) != 1 or not hasattr(y, "dims"):
        raise ValueError("`x` is not given, and `y` is not a labelled 1-D scan whose coordinate holds the scanned values.")
    return y[y.dims[0]].values


def hysteresis_scan(y, x=None) -> dict:
    """An adiabatic up-and-down scan of a parameter split into its two legs, and where they part: the jump of each leg, the interval where the legs sit on different branches, the scan's roughness and how it opens.

    The scan is the sequence ``(x, y)`` in the order it was run, up to the largest *x* and back down; without *x*, *y* is a labelled 1-D array whose coordinate holds the scanned values. The legs share one axis, *x* rounded to six decimals: the points up to the first largest *x* are the ``up`` leg and the rest the ``down`` leg, so a turning point listed once belongs to ``up``. Each leg is read on its own points, the axis values where it has one, so the two legs may be run on different grids. A leg's jump is the *x* its largest absolute step between neighbouring points arrives at, a rise or a drop, the higher *x* of the pair on the way up and the lower on the way down. The legs are apart where they differ by more than half the scan's range, at the values both visit. ``roughness`` is the median absolute second difference along each leg's points, near zero for a smooth branch and raised in proportion to independent noise on the points; ``start_ratio`` is the up leg's value at its lowest *x* over the down leg's at its lowest, 1 for a scan that opens on the branch it settles on, and NaN for a scan without a down leg.

    Returns:
        ``legs`` on ``leg`` (``up``, ``down``) and ``x``, NaN where a leg has no point; ``jump_up`` and ``jump_down``; ``hysteresis_lo`` and ``hysteresis_hi``, the smallest and largest *x* where the legs are apart (NaN where they never are), and ``hysteresis_points``, how many; ``roughness`` and ``start_ratio``.
    """
    legs = _scan_legs(_scanned(y, x), y)
    up, down = legs.sel(leg="up").values, legs.sel(leg="down").values
    apart = np.abs(up - down) > 0.5 * float(legs.max() - legs.min())
    grid = legs["x"].values
    rising, falling = _finite(up), _finite(down)
    curvature = np.abs(np.concatenate([np.diff(rising, n=2), np.diff(falling, n=2)]))
    return {
        "legs": legs,
        "jump_up": _jump(up, grid, rising=True),
        "jump_down": _jump(down, grid, rising=False),
        "hysteresis_lo": float(grid[apart].min()) if apart.any() else np.nan,
        "hysteresis_hi": float(grid[apart].max()) if apart.any() else np.nan,
        "hysteresis_points": int(apart.sum()),
        "roughness": float(np.median(curvature)) if curvature.size else np.nan,
        "start_ratio": float(rising[0] / falling[0]) if falling.size else np.nan,
    }


def _ratio(mine: float, theirs: float) -> float:
    """*mine* over *theirs* for two non-negative numbers, 1 where both are 0 and infinite where only *theirs* is."""
    if theirs == 0:
        return 1.0 if mine == 0 else np.inf
    return mine / theirs


def scan_agreement(y, ref_y, x=None, ref_x=None) -> dict:
    """An adiabatic up-and-down scan set beside a reference scan of the same parameter, point by point on each leg and by where each jumps.

    Each scan is split into its legs as :func:`hysteresis_scan` splits it, *x* and *ref_x* defaulting to the coordinate of *y* and *ref_y*. The points are matched on (leg, scanned value), and only values both scans visit enter. ``jump_up_steps`` and ``jump_down_steps`` count the reference's mean grid steps from its jump to this scan's, rounded to the nearest whole step, positive where this scan jumps at a larger value; ``hysteresis_overlap`` says whether the two intervals where the legs are apart share a value; ``roughness_ratio`` is this scan's roughness over the reference's: 1 where both are 0, as for two noise-free scans, and infinite where only the reference's is.

    Returns:
        ``rms`` and ``max_abs`` of the differences over the matched points, ``n``, their number, ``jump_up_steps``, ``jump_down_steps``, ``hysteresis_overlap`` and ``roughness_ratio``.
    """
    import xarray as xr

    own, ref = hysteresis_scan(y, x), hysteresis_scan(ref_y, ref_x)
    mine, theirs = xr.align(own["legs"], ref["legs"], join="inner")
    difference = (mine - theirs).values
    matched = np.isfinite(difference)
    step = float(np.diff(ref["legs"]["x"].values).mean())
    overlap = (
        own["hysteresis_points"] > 0
        and ref["hysteresis_points"] > 0
        and own["hysteresis_lo"] <= ref["hysteresis_hi"]
        and ref["hysteresis_lo"] <= own["hysteresis_hi"]
    )
    return {
        "rms": float(np.sqrt(np.mean(difference[matched] ** 2))),
        "max_abs": float(np.abs(difference[matched]).max()),
        "n": int(matched.sum()),
        "jump_up_steps": float(round((own["jump_up"] - ref["jump_up"]) / step)),
        "jump_down_steps": float(round((own["jump_down"] - ref["jump_down"]) / step)),
        "hysteresis_overlap": bool(overlap),
        "roughness_ratio": _ratio(own["roughness"], ref["roughness"]),
    }


def _of_kind(specialpoint, kind: str) -> np.ndarray:
    """Which steps of a branch carry a special point of *kind*: a step's label lists its kinds separated by commas, compared without case or surrounding space (:func:`tvbo.run.analysis.bifurcation._label_tokens`)."""
    from tvbo.run.analysis.bifurcation import _label_tokens, _labels

    wanted = kind.strip().lower()
    return np.array([wanted in _label_tokens(label) for label in _labels(np.ravel(specialpoint))], dtype=bool)


def special_points(x, y, specialpoint, kind: str) -> dict:
    """The special points of one kind on a continuation branch, in branch order, and how many there are.

    *x*, *y* and *specialpoint* run along the branch's steps; *specialpoint* holds each step's label, empty where it carries none and several kinds separated by commas where it carries more than one (``fold``, ``hopf``, ``LP``, as the backend names them). A step counts where one of its kinds equals *kind*, without regard to case.

    Returns:
        ``points``, *y* at those steps on ``point`` with *x* there as the coordinate ``x``, and ``count``.
    """
    import xarray as xr

    at = np.flatnonzero(_of_kind(specialpoint, kind))
    points = xr.DataArray(
        np.asarray(y, dtype=float).ravel()[at], dims=["point"], coords={"x": ("point", np.asarray(x, dtype=float).ravel()[at])}
    )
    return {"points": points, "count": int(at.size)}


def branch_by_stability(x, y, stable):
    """A continuation branch split by stability into the two rows a figure draws as a solid and a dashed line.

    *x*, *y* and *stable* run along the branch's steps, *stable* true or non-zero where the step is stable, zero where it is unstable, and NaN where the backend reports neither. The ``stable`` row holds *y* at the stable steps and the ``unstable`` row at the unstable ones, each NaN elsewhere; the unstable row reaches one step into its stable neighbours, so the two lines meet. A step whose flag is NaN is in neither row.

    Returns:
        *y* on ``stability`` (``stable``, ``unstable``) and ``step``, with *x* as the coordinate ``x`` along ``step``.
    """
    import xarray as xr

    flag, values = np.asarray(stable, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    known = np.isfinite(flag)
    steady, unsteady = known & (flag != 0), known & (flag == 0)
    reach = unsteady.copy()
    reach[:-1] |= unsteady[1:]
    reach[1:] |= unsteady[:-1]
    rows = np.stack([np.where(steady, values, np.nan), np.where(reach & known, values, np.nan)])
    return xr.DataArray(
        rows,
        dims=["stability", "step"],
        coords={"stability": ["stable", "unstable"], "x": ("step", np.asarray(x, dtype=float).ravel())},
    )


def zero_crossing(x, y, scale: str = "linear") -> dict:
    """Where *y* first rises from below zero to zero or above as *x* grows, interpolated linearly between the two points that bracket the change, on *x* or on its logarithm.

    The points are taken in ascending order of *x*, and a point with a non-finite coordinate is left out. The crossing is NaN where *y* never reaches zero, and where it is already at zero or above at the smallest *x*, which leaves no rise to locate.

    Returns:
        ``crossing``, the *x* of the crossing, and ``n``, the number of points.
    """
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, got {scale!r}.")
    points = _finite_points(x, y)
    points = points[np.argsort(points[:, 0], kind="stable")]
    at, values = points[:, 0], points[:, 1]
    above = np.flatnonzero(values >= 0)
    if not above.size or above[0] == 0:
        return {"crossing": np.nan, "n": int(len(points))}
    k = above[0]
    ends = at[k - 1 : k + 1] if scale == "linear" else np.log(at[k - 1 : k + 1])
    crossing = float(np.interp(0.0, values[k - 1 : k + 1], ends))
    return {"crossing": crossing if scale == "linear" else float(np.exp(crossing)), "n": int(len(points))}
