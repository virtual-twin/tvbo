"""Controls how many of several tests are false discoveries."""

from __future__ import annotations

import numpy as np

METHODS = ("bh", "by")
"""The false-discovery procedures: Benjamini-Hochberg, and Benjamini-Yekutieli for tests of arbitrary dependence."""


def _rate(q) -> float | None:
    """The false discovery rate *q* as a number, or ``None`` when none is given.

    A rate is one number above 0 and below 1, both ends excluded. At 1 the bound holds for any selection, so nothing is controlled, and the Benjamini-Hochberg rule then keeps every test, as it would for any larger value; at 0 only a p-value of exactly 0 could be kept. NaN, a boolean, text and an array of any length, one entry included, are refused with the two ends and everything beyond them.
    """
    if q is None:
        return None
    value = np.asarray(q)
    number = value.ndim == 0 and value.dtype.kind in "fiu"
    if number and 0.0 < float(value) < 1.0:
        return float(value)
    given = repr(float(value)) if number else f"an array of shape {value.shape}" if value.ndim else repr(q)
    raise ValueError(f"`q` is the rate false discoveries are held to, one number above 0 and below 1, got {given}.")


def _control_family(p: np.ndarray, q, method: str) -> tuple[np.ndarray, np.ndarray]:
    """``(adjusted, selected)`` for one family of p-values, its finite entries the tests and a NaN neither adjusted nor selected."""
    adjusted, selected = np.full(p.shape, np.nan), np.zeros(p.shape, dtype=bool)
    tests = np.flatnonzero(np.isfinite(p))
    if not tests.size:
        return adjusted, selected
    order = tests[np.argsort(p[tests])]
    rank = np.arange(1, tests.size + 1)
    penalty = np.sum(1 / rank) if method == "by" else 1.0
    adjusted[order] = np.clip(np.minimum.accumulate((p[order] * (tests.size / rank) * penalty)[::-1])[::-1], 0.0, 1.0)
    if q is not None:
        below = np.flatnonzero(p[order] <= q * rank / tests.size / penalty)
        selected[order[: below.max() + 1 if below.size else 0]] = True
    return adjusted, selected


def false_discovery_control(p, q=None, method: str = "bh", dim=None) -> dict:
    """The p-values *p* adjusted to control the false discovery rate, and the tests kept at rate *q*.

    The entries of a family that are not NaN are its tests; a NaN is no test, stays NaN, is never selected and is not counted, which is how a test that could not be made is passed in. Any other entry is a probability, and one outside 0 to 1, an infinite one included, is refused. The rate *q* is one number above 0 and below 1 (:func:`_rate`): at 1 nothing would be controlled and at 0 nothing could be kept, so both ends are refused with every value beyond them. A family is all of *p*, or, with *dim*, each run along that dimension, one family per element of the others. ``bh`` is the Benjamini-Hochberg step-up procedure, valid for independent or positively dependent tests, and ``by`` the Benjamini-Yekutieli one, valid under any dependence.

    Returns:
        ``p_adjusted``, shaped and labelled as *p*: the smallest rate at which each test is selected, as :func:`scipy.stats.false_discovery_control` gives it. ``n_tests``, the size of each family. With *q*, ``selected``, true for every test up to the largest p-value that lies at or below ``q`` times its rank over the number of tests, and ``n_selected``, their count per family.
    """
    import xarray as xr

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}.")
    q = _rate(q)
    labelled = p if isinstance(p, xr.DataArray) else xr.DataArray(np.asarray(p, dtype=float))
    if dim is not None and dim not in labelled.dims:
        raise ValueError(f"`p` does not run along {dim!r}; its dimensions are {list(labelled.dims)}.")
    values = np.asarray(labelled.values, dtype=float)
    invalid = ~np.isnan(values) & ~((values >= 0) & (values <= 1))
    if invalid.any():
        first = tuple(int(i) for i in np.argwhere(invalid)[0])
        place = ", ".join(
            f"{d}={labelled.indexes[d][i : i + 1].tolist()[0]!r}" if d in labelled.indexes else f"{d}[{i}]"
            for d, i in zip(labelled.dims, first, strict=True)
        )
        raise ValueError(
            f"`p` holds {int(invalid.sum())} value(s) outside 0 to 1, the first {float(values[first])!r} at {place}; a p-value is a probability, and a test that was not made is NaN."
        )
    last = values.reshape(-1) if dim is None else np.moveaxis(values, labelled.get_axis_num(dim), -1)
    adjusted, selected = np.empty(last.shape), np.empty(last.shape, dtype=bool)
    for at in np.ndindex(*last.shape[:-1]):
        adjusted[at], selected[at] = _control_family(last[at], q, method)

    def back(array):
        """A per-test result as an array shaped and labelled like *p*."""
        return labelled.copy(
            data=array.reshape(values.shape) if dim is None else np.moveaxis(array, -1, labelled.get_axis_num(dim))
        )

    out = {"p_adjusted": back(adjusted), "n_tests": np.isfinite(labelled).sum(dim)}
    if q is not None:
        out |= {"selected": back(selected), "n_selected": back(selected).sum(dim)}
    return out
